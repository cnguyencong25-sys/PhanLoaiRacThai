'use strict';

const $ = id => document.getElementById(id);
const SIZE = 640, IOU = 0.50;
const confidence = $('confidence');
const minConfidence = Number(confidence.min) / 100;
// Thứ tự ID theo data.yaml của mô hình Waste6 COCO40, best.pt (epoch 35).
const names = ['Bìa carton', 'Thủy tinh', 'Kim loại', 'Giấy', 'Nhựa', 'Rác khác'];
const colors = ['#a95500', '#007d89', '#516278', '#267710', '#0967cc', '#8237b9'];
const image = $('picture');
const ctx = image.getContext('2d');
let ort, session, photo, busy = false;
let detections = null, displayedCount = -1;

function message(text, action = '') {
  $('report').hidden = true;
  $('empty').hidden = false;
  $('message').textContent = text;
  $('nextStep').hidden = !action;
  $('nextStep').textContent = action;
}

function lock(value) {
  busy = value;
  for (const id of ['chooseImage', 'nextStep', 'replace']) $(id).disabled = value;
  $('photo').setAttribute('aria-busy', String(value));
}

function error(text) {
  $('error').textContent = text;
  $('error').hidden = !text;
}

// Giải nén các tệp nhúng ở cuối script. Không cần máy chủ hoặc kết nối mạng.
async function unpack(key) {
  const data = assets[key];
  delete assets[key];
  let packed;
  if (Uint8Array.fromBase64) {
    packed = Uint8Array.fromBase64(data);
  } else {
    const padding = data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0;
    packed = new Uint8Array(data.length / 4 * 3 - padding);
    for (let start = 0; start < data.length; start += 65536) {
      const part = atob(data.slice(start, start + 65536));
      const offset = start / 4 * 3;
      for (let k = 0; k < part.length; k++) packed[offset + k] = part.charCodeAt(k);
    }
  }
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function loadModel() {
  const urls = [];
  async function resourceURL(key, type = 'text/javascript') {
    const url = URL.createObjectURL(new Blob([await unpack(key)], {type}));
    urls.push(url);
    return url;
  }
  try {
    ort = (await import(await resourceURL('runtime'))).default;
    ort.env.wasm.wasmPaths = {
      mjs: await resourceURL('glue'),
      wasm: await resourceURL('wasm', 'application/wasm')
    };
    ort.env.wasm.numThreads = 1;
    const model = await ort.InferenceSession.create(await unpack('model'), {
      executionProviders: ['wasm']
    });
    const input = model.inputMetadata[0].shape;
    const output = model.outputMetadata[0].shape;
    if (input.join() !== '1,3,640,640' || output.join() !== '1,10,8400') {
      await model.release();
      throw new Error('shape');
    }
    session = model;
    $('modelStatus').classList.add('ready');
    $('modelText').textContent = 'Đã sẵn sàng';
    return true;
  } catch (e) {
    console.error('YOLO26s', e);
    $('modelText').textContent = 'Lỗi khởi động';
    message('Không nạp được mô hình. Hãy mở trang bằng Chrome hoặc Edge phiên bản mới.', 'Tải lại trang');
    return false;
  } finally {
    for (const url of urls) URL.revokeObjectURL(url);
  }
}

async function loadImage(file) {
  if (busy || !file) return;
  error('');
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type))
    return error('Vui lòng chọn ảnh JPG, PNG hoặc WebP.');
  lock(true);
  try {
    const next = await createImageBitmap(file);
    if (photo) photo.close();
    photo = next;
  } catch {
    error('Không đọc được ảnh này. Hãy chọn một ảnh khác.');
    return;
  } finally {
    lock(false);
  }
  $('chooseImage').hidden = true;
  $('preview').hidden = false;
  $('save').hidden = true;
  // Giữ đúng tỉ lệ ảnh, hạn chế bộ nhớ khi dùng ảnh điện thoại.
  const scale = Math.min(1, 2400 / Math.max(photo.width, photo.height));
  image.width = Math.max(1, Math.round(photo.width * scale));
  image.height = Math.max(1, Math.round(photo.height * scale));
  ctx.drawImage(photo, 0, 0, image.width, image.height);
  await detect();
}

// Đệm hai bên hoặc trên dưới, sau đó đổi RGBA thành 3 kênh RGB [0, 1].
function prepare() {
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = SIZE;
  const g = tmp.getContext('2d');
  const ratio = SIZE / Math.max(photo.width, photo.height);
  const w = Math.max(1, Math.round(photo.width * ratio)), h = Math.max(1, Math.round(photo.height * ratio));
  const x = Math.floor((SIZE - w) / 2), y = Math.floor((SIZE - h) / 2);
  g.fillStyle = '#727272';
  g.fillRect(0, 0, SIZE, SIZE);
  g.drawImage(photo, x, y, w, h);
  const rgba = g.getImageData(0, 0, SIZE, SIZE).data;
  const n = SIZE * SIZE, rgb = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    rgb[i] = rgba[i * 4] / 255;
    rgb[i + n] = rgba[i * 4 + 1] / 255;
    rgb[i + 2 * n] = rgba[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor('float32', rgb, [1, 3, SIZE, SIZE]), x, y, w, h };
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const area = box => (box.x2 - box.x1) * (box.y2 - box.y1);
  return w * h / (area(a) + area(b) - w * h);
}

function decode(output, pad) {
  // 4 tọa độ tâm và kích thước, tiếp theo là 6 điểm phân lớp.
  const a = output.data, n = output.dims[2], candidates = [];
  for (let i = 0; i < n; i++) {
    let id = 0, score = a[4*n + i];
    for (let k = 1; k < names.length; k++) {
      const v = a[(4+k)*n + i];
      if (v > score) { id = k; score = v; }
    }
    if (score < minConfidence) continue;
    const x = a[i], y = a[n+i], w = a[2*n+i], h = a[3*n+i];
    candidates.push({id, score, x1:x-w/2, y1:y-h/2, x2:x+w/2, y2:y+h/2});
  }
  // NMS theo từng lớp, rồi chiếu khung từ ảnh 640 px về ảnh hiển thị.
  const kept = [];
  for (const b of candidates.sort((a,b) => b.score - a.score)) {
    if (!kept.some(k => k.id === b.id && iou(k, b) > IOU)) kept.push(b);
    if (kept.length === 100) break;
  }
  const X = x => Math.max(0, Math.min(image.width, (x-pad.x)*image.width/pad.w));
  const Y = y => Math.max(0, Math.min(image.height, (y-pad.y)*image.height/pad.h));
  return kept.map(b => ({...b, x1:X(b.x1), y1:Y(b.y1), x2:X(b.x2), y2:Y(b.y2)}))
             .filter(b => b.x2 > b.x1 && b.y2 > b.y1);
}

// NMS giữ khung theo điểm giảm dần. Kéo thanh chỉ lọc lại kết quả của ảnh hiện tại.
function updateConfidence() {
  const percent = confidence.value + '%';
  $('confidenceValue').value = percent;
  confidence.setAttribute('aria-valuetext', percent);
  if (detections === null) return;
  const boxes = detections.filter(b => b.score >= confidence.valueAsNumber / 100);
  if (boxes.length === displayedCount) return;
  show(boxes);
  displayedCount = boxes.length;
}

confidence.addEventListener('input', updateConfidence);
$('resetConfidence').onclick = () => {
  confidence.value = confidence.defaultValue;
  updateConfidence();
};
updateConfidence();

function show(boxes) {
  ctx.clearRect(0, 0, image.width, image.height);
  ctx.drawImage(photo, 0, 0, image.width, image.height);
  $('empty').hidden = true;
  $('report').hidden = false;
  $('items').replaceChildren();
  if (boxes.length) {
    $('total').textContent = boxes.length + ' vật thể · ' + new Set(boxes.map(b => b.id)).size + ' loại rác';
  } else if (detections.length) {
    const best = Math.floor(detections[0].score * 100);
    $('total').textContent = 'Chưa có vật thể nào đạt ngưỡng. Giảm xuống ' + best + '% để xem dự đoán có điểm cao nhất.';
  } else {
    $('total').textContent = 'Chưa phát hiện vật thể nào. Hãy thử ảnh rõ hơn hoặc chụp gần hơn.';
  }
  const size = Math.max(10, Math.round(Math.min(Math.max(image.width, image.height) / 31, image.width / 15)));
  ctx.lineWidth = Math.max(2, size / 6);
  ctx.font = 'bold ' + size + 'px "Segoe UI", sans-serif';
  ctx.textBaseline = 'middle';
  // Vẽ tất cả khung trước để đường viền không cắt qua chữ.
  for (const b of boxes) {
    ctx.strokeStyle = colors[b.id];
    ctx.strokeRect(b.x1, b.y1, b.x2-b.x1, b.y2-b.y1);
  }
  const labels = [];
  boxes.forEach((b, i) => {
    const name = names[b.id], color = colors[b.id], percent = Math.round(b.score * 100) + '%';
    ctx.fillStyle = color;
    const label = (i+1) + '. ' + name + ' ' + percent;
    const h = size * 1.55, w = Math.min(image.width, ctx.measureText(label).width + size);
    const x = Math.min(b.x1, image.width - w);
    const y = [b.y1-h, b.y1, b.y2-h, b.y2].find(top =>
      top >= 0 && top+h <= image.height &&
      !labels.some(l => x < l.x+l.w && x+w > l.x && Math.abs(top-l.y) < h)
    ) ?? Math.max(0, Math.min(b.y1, image.height-h));
    labels.push({x, y, w});
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = 'white';
    ctx.fillText(label, x+size/2, y+h/2, w-size);
    const row = document.createElement('li');
    const number = document.createElement('span'), confidence = document.createElement('b');
    number.textContent = i+1;
    number.style.setProperty('--color', color);
    confidence.textContent = percent;
    row.append(number, name, confidence);
    $('items').append(row);
  });
  image.setAttribute('aria-label', $('total').textContent);
  $('save').hidden = !boxes.length;
}

async function detect() {
  lock(true);
  detections = null;
  displayedCount = -1;
  error('');
  $('save').hidden = true;
  try {
    if (!session) {
      message('Đang nạp mô hình…');
      if (!await modelReady) {
        message('Không nạp được mô hình. Hãy mở trang bằng Chrome hoặc Edge phiên bản mới.', 'Tải lại trang');
        return;
      }
    }
    message('Đang nhận diện…');
    const pad = prepare();
    const result = await session.run({[session.inputNames[0]]:pad.tensor});
    detections = decode(result[session.outputNames[0]], pad);
    updateConfidence();
  } catch {
    message('Không thể phân loại ảnh này.', 'Thử lại');
  } finally {
    lock(false);
  }
}

$('chooseImage').onclick = $('replace').onclick = () => $('imageFile').click();
$('nextStep').onclick = () => session ? detect() : location.reload();
$('imageFile').onchange = e => { loadImage(e.target.files[0]); e.target.value = ''; };
document.ondragover = e => e.preventDefault();
document.ondrop = e => e.preventDefault();
$('photo').ondragover = e => { e.preventDefault(); $('photo').classList.add('drag'); };
$('photo').ondragleave = () => $('photo').classList.remove('drag');
$('photo').ondrop = e => {
  e.preventDefault();
  $('photo').classList.remove('drag');
  loadImage(e.dataTransfer.files[0]);
};
$('save').onclick = () => image.toBlob(blob => {
  if (!blob) return error('Không thể lưu ảnh kết quả.');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'TrashEye-ket-qua.png';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
});

// YOLO26s và ONNX Runtime Web 1.22.0 (gzip / Base64).
const assets = {
  /* Dữ liệu nhúng nằm trong Web/script.js */
};
const modelReady = loadModel();
