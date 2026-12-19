export class NeuralNet {
  constructor(hiddenSize = 8, act = 'tanh', lr = 0.08) {
    this.act = act;
    this.lr = lr;
    this.hiddenSize = hiddenSize;
    this.W1 = new Float32Array(hiddenSize * 2);
    this.b1 = new Float32Array(hiddenSize);
    this.W2 = new Float32Array(hiddenSize);
    this.b2 = new Float32Array(1);
    this.init();
  }

  init() {
    const h = this.hiddenSize;
    for (let i = 0; i < h * 2; i++) this.W1[i] = (Math.random() * 2 - 1) * 0.8;
    for (let i = 0; i < h; i++) this.b1[i] = (Math.random() * 2 - 1) * 0.2;
    for (let i = 0; i < h; i++) this.W2[i] = (Math.random() * 2 - 1) * 0.8;
    this.b2[0] = 0;
  }

  activate(x) {
    if (this.act === 'tanh') return Math.tanh(x);
    if (this.act === 'relu') return Math.max(0, x);
    return 1 / (1 + Math.exp(-x));
  }

  activateDeriv(x) {
    if (this.act === 'tanh') {
      const t = Math.tanh(x);
      return 1 - t * t;
    }
    if (this.act === 'relu') return x > 0 ? 1 : 0;
    const s = 1 / (1 + Math.exp(-x));
    return s * (1 - s);
  }

  forward(x, y) {
    const h = this.hiddenSize;
    const z1 = new Float32Array(h);
    const a1 = new Float32Array(h);
    for (let i = 0; i < h; i++) {
      z1[i] = this.W1[i * 2] * x + this.W1[i * 2 + 1] * y + this.b1[i];
      a1[i] = this.activate(z1[i]);
    }
    let z2 = this.b2[0];
    for (let i = 0; i < h; i++) z2 += this.W2[i] * a1[i];
    const out = 1 / (1 + Math.exp(-z2));
    return { z1, a1, z2, out };
  }

  train(x, y, label) {
    const h = this.hiddenSize;
    const { z1, a1, out } = this.forward(x, y);
    const dOut = (out - label) * out * (1 - out);
    const dA1 = new Float32Array(h);
    for (let i = 0; i < h; i++) dA1[i] = dOut * this.W2[i];
    for (let i = 0; i < h; i++) this.W2[i] -= this.lr * dOut * a1[i];
    this.b2[0] -= this.lr * dOut;
    for (let i = 0; i < h; i++) {
      const dZ1 = dA1[i] * this.activateDeriv(z1[i]);
      this.b1[i] -= this.lr * dZ1;
      this.W1[i * 2] -= this.lr * dZ1 * x;
      this.W1[i * 2 + 1] -= this.lr * dZ1 * y;
    }
  }
}

export function createDataset(type) {
  const data = [];
  if (type === 'xor') {
    for (let i = 0; i < 120; i++) {
      const x = Math.random() * 2 - 1;
      const y = Math.random() * 2 - 1;
      data.push({ x, y, label: x * y > 0 ? 1 : 0 });
    }
  } else if (type === 'circle') {
    for (let i = 0; i < 120; i++) {
      const r = Math.random() * 0.9;
      const a = Math.random() * Math.PI * 2;
      const x = r * Math.cos(a), y = r * Math.sin(a);
      data.push({ x, y, label: r < 0.45 ? 0 : 1 });
    }
  } else if (type === 'spiral') {
    for (let i = 0; i < 120; i++) {
      const t = (i / 120) * 3 * Math.PI;
      const r = t / (3 * Math.PI);
      data.push({ x: r * Math.cos(t), y: r * Math.sin(t), label: 0 });
      data.push({ x: r * Math.cos(t + Math.PI), y: r * Math.sin(t + Math.PI), label: 1 });
    }
  }
  return data;
}

export function evaluate(net, data) {
  let loss = 0, correct = 0;
  for (const d of data) {
    const { out } = net.forward(d.x, d.y);
    loss += (out - d.label) ** 2;
    if ((out > 0.5 ? 1 : 0) === d.label) correct++;
  }
  return { loss: loss / data.length, accuracy: correct / data.length };
}
