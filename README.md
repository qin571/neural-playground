# Neural Playground

[![CI](https://github.com/qin571/neural-playground/actions/workflows/ci.yml/badge.svg)](https://github.com/qin571/neural-playground/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-blue)
![Zero Dependency](https://img.shields.io/badge/dependencies-zero-brightgreen)

> 零依赖神经网络引擎与交互式 MLP 可视化演示。

## 🔗 在线演示

**https://qin571.github.io/neural-playground/**

点击画布添加数据点，网络实时训练并渲染决策边界。

## 作为工具库使用

```js
import { NeuralNet, createDataset, evaluate } from './src/mlp.js';

const net = new NeuralNet(8, 'tanh', 0.08);
const data = createDataset('xor');

for (let i = 0; i < 2000; i++) {
  for (const d of data) net.train(d.x, d.y, d.label);
}

console.log(evaluate(net, data));
