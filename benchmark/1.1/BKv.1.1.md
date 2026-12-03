PyTorch version : 2.11.0+cu128
GPU available   : True
GPU name        : Tesla T4

### Load Dataset

Total samples : 525
Intents       : 13

intent
working_hours         56
book_appointment      50
emergency             48
cancel_appointment    41
doctor_info           40
lab_results           40
department_info       40
greeting              40
prescription_info     40
goodbye               40
insurance_info        30
billing_payment       30
patient_records       30


```py
counts = df['intent'].value_counts()
plt.figure(figsize=(10, 4))
counts.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Samples per Intent')
plt.xlabel('Intent')
plt.ylabel('Count')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()
```

![alt text](image.png)


### Encode Labels and Split

```py
unique_labels = sorted(df['intent'].unique().tolist())
label2id = {label: idx for idx, label in enumerate(unique_labels)}
id2label = {idx: label for label, idx in label2id.items()}

print('Label map:')
for label, idx in label2id.items():
    print(f'  {idx} -> {label}')

df['label'] = df['intent'].map(label2id)
```

Label map:
  0 -> billing_payment
  1 -> book_appointment
  2 -> cancel_appointment
  3 -> department_info
  4 -> doctor_info
  5 -> emergency
  6 -> goodbye
  7 -> greeting
  8 -> insurance_info
  9 -> lab_results
  10 -> patient_records
  11 -> prescription_info
  12 -> working_hours


### Load Model and Train

```py
NUM_LABELS = len(unique_labels)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
)

total_params    = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Total params     : {total_params:,}')
print(f'Trainable params : {trainable_params:,}')
```

Key                                        | Status     | 
-------------------------------------------+------------+-
cls.predictions.transform.LayerNorm.weight | UNEXPECTED | 
cls.predictions.bias                       | UNEXPECTED | 
cls.seq_relationship.weight                | UNEXPECTED | 
cls.predictions.transform.LayerNorm.bias   | UNEXPECTED | 
cls.predictions.transform.dense.weight     | UNEXPECTED | 
cls.seq_relationship.bias                  | UNEXPECTED | 
cls.predictions.transform.dense.bias       | UNEXPECTED | 
classifier.bias                            | MISSING    | 
classifier.weight                          | MISSING    | 

Total params     : 135,203,341
Trainable params : 135,203,341


```py
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

print('Starting training...')
trainer.train()
```


Epoch	Training Loss	Validation Loss	Accuracy	F1 Macro
1   	2.430762    	2.289909	0.409524    	0.342177
2	    1.850073	    1.644387	0.752381	    0.723446
3   	1.217053    	1.056964	0.838095    	0.815744
4	    0.741226    	0.677057	0.885714	    0.883491
5   	0.370712    	0.501224	0.914286    	0.919099
6	    0.265358    	0.394839	0.923810    	0.927932
7   	0.136149    	0.335370	0.914286    	0.919564
8	    0.100720    	0.314278	0.923810    	0.927932
9   	0.081229    	0.300493	0.923810    	0.927758


### Evaluate

```py
results = trainer.evaluate()
print(f"Validation Accuracy : {results['eval_accuracy']:.4f}")
print(f"Validation F1 Macro : {results['eval_f1_macro']:.4f}")
```

Training Loss	Validation Loss	Epoch	Accuracy	F1 Macro
0.081229    	0.394839    	9   	0.923810	0.927932
Validation Accuracy : 0.9238
Validation F1 Macro : 0.9279


```py
preds_output = trainer.predict(val_ds)
preds  = np.argmax(preds_output.predictions, axis=-1)
labels = preds_output.label_ids

print(classification_report(labels, preds, target_names=unique_labels))

cm = confusion_matrix(labels, preds)
plt.figure(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=unique_labels,
    yticklabels=unique_labels,
)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()
```

                    precision    recall  f1-score   support

   billing_payment       1.00      0.83      0.91         6
  book_appointment       0.89      0.80      0.84        10
cancel_appointment       1.00      1.00      1.00         8
   department_info       1.00      0.88      0.93         8
       doctor_info       0.89      1.00      0.94         8
         emergency       0.89      0.80      0.84        10
           goodbye       1.00      0.88      0.93         8
          greeting       0.80      1.00      0.89         8
    insurance_info       0.86      1.00      0.92         6
       lab_results       1.00      0.88      0.93         8
   patient_records       1.00      1.00      1.00         6
 prescription_info       1.00      1.00      1.00         8
     working_hours       0.85      1.00      0.92        11

          accuracy                           0.92       105
         macro avg       0.94      0.93      0.93       105
      weighted avg       0.93      0.92      0.92       105

![alt text](image-1.png)



```py
log_history  = trainer.state.log_history
train_losses = [(e['epoch'], e['loss'])      for e in log_history if 'loss' in e and 'eval_loss' not in e]
val_losses   = [(e['epoch'], e['eval_loss']) for e in log_history if 'eval_loss' in e]

if train_losses and val_losses:
    plt.figure(figsize=(9, 4))
    plt.plot(*zip(*train_losses), label='Train Loss', marker='o')
    plt.plot(*zip(*val_losses),   label='Val Loss',   marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training vs Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()
else:
    print('No loss history to plot.')
```

![alt text](image-2.png)


### Inference
Text                                     Intent                 Confidence
----------------------------------------------------------------------
ابغى موعد عند طبيب عيون                  book_appointment       0.9132
متى تجهز نتيجة التحليل                   lab_results            0.8735
وين قسم الطوارئ                          department_info        0.8855
انتهت حبوبي وابغى وصفة                   prescription_info      0.8883
هل المستشفى مفتوح الجمعة                 working_hours          0.9137
السلام عليكم                              greeting               0.904
شكرا مع السلامة                           goodbye                0.9315