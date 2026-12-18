import { NamedTensor } from '../api/models';
import { MapTensor } from './layout';

/** Puts all tensors in one flat array, in order, with the offset of each tensor (what the parameter map draws). */
export function flattenWeights(tensors: readonly NamedTensor[]): {
  tensors: MapTensor[];
  values: Float32Array;
} {
  const map: MapTensor[] = [];
  let total = 0;
  for (const t of tensors) {
    map.push({ name: t.name, shape: t.shape, offset: total });
    total += t.values.length;
  }
  const values = new Float32Array(total);
  tensors.forEach((t, i) => values.set(t.values, map[i].offset));
  return { tensors: map, values };
}
