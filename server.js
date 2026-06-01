// server.js
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const ort = require('onnxruntime-node');
const { createCanvas, loadImage } = require('canvas');
const path = require('path');
const fs = require('fs');

const app = express();
const PORT = process.env.PORT || 3001;
const IMG_SIZE = 64;
const CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary'];

app.use(cors());
app.use(express.json());

const upload = multer({ dest: 'uploads/' });
if (!fs.existsSync('uploads')) fs.mkdirSync('uploads');

let session;
async function loadModel() {
  const modelPath = path.join(__dirname, 'model', 'modelo_tumores.onnx');
  session = await ort.InferenceSession.create(modelPath);
  console.log('Modelo ONNX cargado correctamente');
}

app.post('/api/clasificar', upload.single('image'), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'No se envio imagen' });
  try {
    const img = await loadImage(req.file.path);
    const canvas = createCanvas(IMG_SIZE, IMG_SIZE);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
    const imageData = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);

    const rgbData = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
    let idx = 0;
    for (let i = 0; i < imageData.data.length; i += 4) {
      rgbData[idx++] = imageData.data[i]     / 255;
      rgbData[idx++] = imageData.data[i + 1] / 255;
      rgbData[idx++] = imageData.data[i + 2] / 255;
    }

    const tensor = new ort.Tensor('float32', rgbData, [1, IMG_SIZE, IMG_SIZE, 3]);
    const inputName = session.inputNames[0];
    const results = await session.run({ [inputName]: tensor });
    const outputName = session.outputNames[0];
    const probabilities = Array.from(results[outputName].data);
    const predictedIndex = probabilities.indexOf(Math.max(...probabilities));

    const result = {
      prediction: CLASSES[predictedIndex].toUpperCase(),
      probabilities: CLASSES.reduce((acc, c, i) => ({
        ...acc, [c]: parseFloat(probabilities[i].toFixed(4))
      }), {})
    };

    fs.unlinkSync(req.file.path);
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al clasificar la imagen' });
  }
});

app.get('/', (req, res) => res.send('Backend CNN activo'));

loadModel().then(() => {
  app.listen(PORT, () => console.log(`Servidor corriendo en puerto ${PORT}`));
}).catch(err => {
  console.error('Error cargando modelo:', err);
  process.exit(1);
});
