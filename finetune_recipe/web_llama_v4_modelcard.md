---
library_name: transformers
license: other
base_model: /content/web_finetune_package/model/Llama-3.1-8B-Instruct
tags:
- llama-factory
- full
- generated_from_trainer
model-index:
- name: web_llama_v3
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# web_llama_v3

This model is a fine-tuned version of [/content/web_finetune_package/model/Llama-3.1-8B-Instruct](https://huggingface.co//content/web_finetune_package/model/Llama-3.1-8B-Instruct) on the web_policy_sft dataset.
It achieves the following results on the evaluation set:
- Loss: 0.2430

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 1e-05
- train_batch_size: 2
- eval_batch_size: 1
- seed: 42
- gradient_accumulation_steps: 64
- total_train_batch_size: 128
- optimizer: Use OptimizerNames.PAGED_ADAMW_8BIT with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- lr_scheduler_warmup_ratio: 0.1
- num_epochs: 1

### Training results

| Training Loss | Epoch  | Step | Validation Loss |
|:-------------:|:------:|:----:|:---------------:|
| 0.275         | 0.7121 | 50   | 0.2455          |


### Framework versions

- Transformers 4.47.1
- Pytorch 2.11.0+cu128
- Datasets 4.0.0
- Tokenizers 0.21.4
