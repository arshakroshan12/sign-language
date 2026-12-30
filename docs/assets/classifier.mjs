// The exported Keras model uses channels-last tensors and float32 weights.
const layers = [[3 * 32, 32], [3 * 32 * 64, 64], [896 * 128, 128], [128 * 64, 64], [64 * 27, 27]];

function convolve(input, height, channels, filters, { kernel, bias }) {
  const width = 2;
  const output = new Float32Array((height - 2) * width * filters);
  for (let row = 0; row < height - 2; row += 1) {
    for (let column = 0; column < width; column += 1) {
      for (let filter = 0; filter < filters; filter += 1) {
        let sum = bias[filter];
        for (let offset = 0; offset < 3; offset += 1) {
          const inputStart = ((row + offset) * width + column) * channels;
          const weightStart = offset * channels * filters + filter;
          for (let channel = 0; channel < channels; channel += 1) {
            sum += input[inputStart + channel] * kernel[weightStart + channel * filters];
          }
        }
        output[(row * width + column) * filters + filter] = Math.max(0, sum);
      }
    }
  }
  return output;
}

function maxPool(input) {
  const rowWidth = 2 * 32;
  const output = new Float32Array(9 * rowWidth);
  for (let row = 0; row < 9; row += 1) {
    const start = row * 2 * rowWidth;
    for (let i = 0; i < rowWidth; i += 1) {
      output[row * rowWidth + i] = Math.max(input[start + i], input[start + rowWidth + i]);
    }
  }
  return output;
}

function dense(input, { kernel, bias }, relu) {
  const output = new Float32Array(bias.length);
  for (let unit = 0; unit < output.length; unit += 1) {
    let sum = bias[unit];
    for (let i = 0; i < input.length; i += 1) {
      sum += input[i] * kernel[i * output.length + unit];
    }
    output[unit] = relu ? Math.max(0, sum) : sum;
  }
  return output;
}

export function createClassifier(metadata, buffer) {
  const { mean, scale, labels } = metadata;
  const expectedBytes = layers.reduce((total, [kernel, bias]) => total + (kernel + bias) * 4, 0);
  if (buffer.byteLength !== expectedBytes || mean.length !== 42 || scale.length !== 42 || labels.length !== 27) {
    throw new Error("Incompatible classifier files.");
  }
  const data = new DataView(buffer);
  let position = 0;
  const read = (length) => Float32Array.from({ length }, () => {
    const value = data.getFloat32(position, true);
    position += 4;
    return value;
  });
  const [firstConv, secondConv, firstDense, secondDense, finalDense] = layers.map(([kernel, bias]) => ({
    kernel: read(kernel),
    bias: read(bias),
  }));
  return (coordinates) => {
    const input = Float32Array.from(coordinates, (coordinate, i) => (coordinate - mean[i]) / scale[i]);
    const features = convolve(maxPool(convolve(input, 21, 1, 32, firstConv)), 9, 32, 64, secondConv);
    const hidden = dense(dense(features, firstDense, true), secondDense, true);
    const scores = dense(hidden, finalDense, false);
    const highest = Math.max(...scores);
    const exponentials = Array.from(scores, (score) => Math.exp(score - highest));
    const total = exponentials.reduce((sum, value) => sum + value, 0);
    const index = scores.indexOf(highest);
    return { label: labels[index], confidence: 1 / total, probabilities: exponentials.map((value) => value / total) };
  };
}
