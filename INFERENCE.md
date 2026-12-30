# Inference specification · v1.0.0

## File

Read `motion-hybrid-v1.local` as 17,013 little-endian IEEE 754 float32 values, without a header. Verify the SHA-256 digest before loading.

```
490f94fd2fe15088833a518f61e288f5f9205ca79dc767448994a877d5af6f5a
```

Read each dense layer as a row-major matrix of shape (outputs, inputs), immediately followed by one bias per output. Apply the matrix to a column vector, add the bias and apply the indicated activation. Offsets count floats from zero.

| Network | Offset | Inputs | Outputs | Activation |
| --- | ---: | ---: | ---: | --- |
| Gate | 0 | 96 | 96 | SiLU |
| Gate | 9312 | 96 | 48 | SiLU |
| Gate | 13968 | 48 | 1 | Linear |
| Mixer | 14017 | 26 | 48 | ReLU |
| Mixer | 15313 | 48 | 32 | ReLU |
| Mixer | 16881 | 32 | 4 | Softmax |

## Input

Sample eight frames oldest first, ending at the current frame. Select distinct observations nearest to each 100 ms step, within 50 ms. Use original measurements for history. Reset on a camera change, tracking loss or a gap over 160 ms. During warm-up, pass through the original pose.

Each point is (x, y, confidence). Normalize x by image width and y by height, with top-left origin and y increasing downwards. Use Euclidean distances in this normalized plane. Use the subject's left and right consistently.

| ID | Joint | Reference A | Reference B | Group |
| ---: | --- | ---: | ---: | ---: |
| 0 | Nose | 1 | 2 | 0 |
| 1 | Left shoulder | 2 | 3 | 1 |
| 2 | Right shoulder | 1 | 4 | 1 |
| 3 | Left elbow | 1 | 5 | 2 |
| 4 | Right elbow | 2 | 6 | 2 |
| 5 | Left wrist | 3 | 1 | 3 |
| 6 | Right wrist | 4 | 2 | 3 |
| 7 | Left hip | 1 | 8 | 4 |
| 8 | Right hip | 2 | 7 | 4 |

The live integration corrects IDs 1–8. Require both shoulders and the target in frame at confidence ≥ 0.55 throughout. Require shoulder span above 0.08 throughout. Let S be the shoulder span at the oldest frame. Treat estimated, nonfinite or low-confidence (< 0.35) references as missing with confidence zero. Clip confidence to [0,1].

## Context gate

For each of the seven successive frame pairs, concatenate these 13 values in order.

1. Six displacement components (current minus prior, divided by S), x then y for target, A and B.
2. Two changes in target-to-reference distance, A then B, divided by S.
3. Two current target-to-reference distances, A then B, divided by S.
4. Three current confidences for target, A and B.

Use zero for any feature requiring a missing point. Apply `sign(v) * log1p(30 * abs(v))` to the first ten values of each pair. Flatten chronologically and append a five-element one-hot group vector, giving 96 inputs. Use SiLU(x) = x / (1 + exp(-x)). For gate output g, correction strength is `clip((g - 4) / 4, 0, 1)`. If zero, keep the current measurement.

## Temporal mixer

Take the seven normalized target displacements from the same window. Flatten all seven (dx, dy) pairs in time order, then append their seven Euclidean magnitudes. Apply `sign(v) * log1p(40 * abs(v))` to each of those 21 values. Append the same five group indicators. Apply the mixer, using a numerically stable softmax at the output.

Take the weighted mean of the last four original target positions, oldest first. Interpolate from the current point to this mean by the gate strength. Apply corrections independently using the same raw history for all joints. If hand landmarks are attached to a wrist, translate all of them by the wrist correction to preserve finger geometry. Leave depth unchanged.

A constant sequence must return the original position. For any valid sequence the corrected position remains in the convex hull of its last four observations.
