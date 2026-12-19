import test from 'node:test';
import assert from 'node:assert/strict';
import { NeuralNet, createDataset, evaluate } from './src/mlp.js';

test('forward output is in [0, 1]', () => {
  const net = new NeuralNet(8, 'tanh');
  for (let i = 0; i < 50; i++) {
    const { out } = net.forward(Math.random() * 2 - 1, Math.random() * 2 - 1);
    assert.ok(out >= 0 && out <= 1);
  }
});

test('training reduces loss on XOR', () => {
  const net = new NeuralNet(8, 'tanh', 0.1);
  const data = [
    { x: 1, y: 1, label: 1 },
    { x: 1, y: -1, label: 0 },
    { x: -1, y: 1, label: 0 },
    { x: -1, y: -1, label: 1 }
  ];
  const before = evaluate(net, data).loss;
  for (let i = 0; i < 1500; i++) {
    for (const d of data) net.train(d.x, d.y, d.label);
  }
  const after = evaluate(net, data).loss;
  assert.ok(after < before, `loss did not decrease: ${before} -> ${after}`);
});

test('dataset generator works', () => {
  for (const type of ['xor', 'circle', 'spiral']) {
    const data = createDataset(type);
    assert.ok(data.length > 0);
    assert.ok(data.every(d => d.label === 0 || d.label === 1));
  }
});
