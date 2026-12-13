# Fruit image model comparison

## Summary

Both saved models were evaluated on the same 2,000-image official test partition from the prepared 9,331-image dataset. These are benchmark results, **not proof of real-world generalization**. Neither model was retrained.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Test loss | Best validation accuracy | Epochs | Total params | Trainable params | File size (MiB) | CPU median (ms) | CPU P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 98.25% | 98.31% | 98.25% | 98.24% | 0.07165 | 99.52% (epoch 18) | 23 | 111,946 | 111,498 | 1.37 | 1084.58 | 1174.41 |
| MobileNetV2 | 99.10% | 99.15% | 99.10% | 99.11% | 0.04719 | 100.00% (epoch 20) | 30 | 2,423,242 | 1,675,978 | 22.62 | 720.05 | 837.27 |

## Training history

- **Custom CNN:** final train accuracy 98.14%; final validation accuracy 98.91%; final train loss 0.05571; final validation loss 0.02744; best validation loss 0.02199 at epoch 18.
- **MobileNetV2:** final train accuracy 99.78%; final validation accuracy 100.00%; final train loss 0.00870; final validation loss 0.00146; best validation loss 0.00089 at epoch 25.

## Per-class test results

| Class | CNN precision | CNN recall | CNN F1 | MobileNet precision | MobileNet recall | MobileNet F1 |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 95.10% | 97.00% | 96.04% | 92.56% | 99.50% | 95.90% |
| Banana | 97.09% | 100.00% | 98.52% | 100.00% | 99.50% | 99.75% |
| Orange | 99.50% | 100.00% | 99.75% | 100.00% | 100.00% | 100.00% |
| Mango | 100.00% | 88.50% | 93.90% | 100.00% | 97.50% | 98.73% |
| Lemon | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Grape | 100.00% | 100.00% | 100.00% | 99.50% | 100.00% | 99.75% |
| Strawberry | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Pineapple | 99.50% | 100.00% | 99.75% | 100.00% | 100.00% | 100.00% |
| Pear | 91.94% | 97.00% | 94.40% | 99.47% | 94.50% | 96.92% |
| Kiwi | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

## Latency protocol

Measured on local `/CPU:0` with batch size 1, same five genuine training images from Apple, Orange, Lemon, Strawberry, Pear, 3 warm-ups per image per model and 10 timed repetitions per image (50 timed calls per model). Preprocessing was excluded from timing; inputs were raw 128x128 RGB float32 pixels and output tensors were synchronized with `.numpy()`. These timings are machine/runtime-specific.

## Recommendation

**Recommended default: MobileNetV2.** It has higher saved validation and official-test scores and was faster in this CPU benchmark. Its 22.62 MiB model file is 16.5x larger than the Custom CNN's, so the Custom CNN remains an option for storage-constrained deployments. MobileNetV2 test accuracy is 99.10% versus 98.25%, best validation accuracy is 100.00% versus 99.52%, and median CPU latency is 720.05 ms versus 1084.58 ms.

## Limitations

The dataset source has no specimen IDs. Grouping by numeric filename index keeps known rotations together, but related physical specimens may still cross adjacent indices/varieties or official partitions. See `data/dataset_info.md`. Scores on this official test split do not establish real-world generalization. Softmax scores are not calibrated correctness guarantees.

## Comparison visualizations

- [Aggregate test metrics](comparison/test_metrics_comparison.png)
- [Per-class F1](comparison/per_class_f1_comparison.png)
- [Model size](comparison/model_size_comparison.png)
- [CPU latency](comparison/inference_latency_comparison.png)
- [Side-by-side confusion matrices](comparison/confusion_matrices_side_by_side.png)
- [Training/validation accuracy](comparison/training_validation_accuracy.png)
- [Training/validation loss](comparison/training_validation_loss.png)
