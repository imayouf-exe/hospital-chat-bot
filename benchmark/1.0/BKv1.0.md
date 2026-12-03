PyTorch version : 2.11.0+cu128
GPU available   : True
GPU name        : Tesla T4

Total samples : 459
Intents       : 13


intent
book_appointment      50
cancel_appointment    41
working_hours         41
department_info       40
doctor_info           40
lab_results           40
prescription_info     40
billing_payment       30
emergency             30
patient_records       30
insurance_info        29
greeting              24
goodbye               24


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
1	    2.398291	    2.363557	0.260870	    0.185659
2	    1.929932	    1.812797	0.586957	    0.527991
3	    1.388306	    1.277954	0.869565	    0.857411
4	    0.978088	    0.867612	0.902174	    0.895820
5	    0.664110	    0.617899	0.891304	    0.882973
6	    0.357837	    0.510767	0.902174	    0.895883
7	    0.435287	    0.444378	0.902174	    0.895372
8	    0.218025	    0.409400	0.913043	    0.906324
9	    0.157590	    0.420556	0.891304    	0.886716
10	    0.175827	    0.401879	0.913043	    0.906324


### Evaluate

```py
results = trainer.evaluate()
print(f"Validation Accuracy : {results['eval_accuracy']:.4f}")
print(f"Validation F1 Macro : {results['eval_f1_macro']:.4f}")
```
Training Loss	Validation Loss	Epoch	Accuracy	F1 Macro
0.175827	    0.409400	    10	    0.913043	0.906324
Validation Accuracy : 0.9130
Validation F1 Macro : 0.9063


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

   billing_payment       0.86      1.00      0.92         6
  book_appointment       0.90      0.90      0.90        10
cancel_appointment       1.00      1.00      1.00         8
   department_info       0.88      0.88      0.88         8
       doctor_info       1.00      1.00      1.00         8
         emergency       1.00      0.67      0.80         6
           goodbye       0.80      0.80      0.80         5
          greeting       0.67      0.80      0.73         5
    insurance_info       1.00      1.00      1.00         6
       lab_results       1.00      1.00      1.00         8
   patient_records       1.00      1.00      1.00         6
 prescription_info       1.00      0.88      0.93         8
     working_hours       0.78      0.88      0.82         8

          accuracy                           0.91        92
         macro avg       0.91      0.91      0.91        92
      weighted avg       0.92      0.91      0.91        92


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

```py

inf_tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
inf_model     = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
inf_model.eval()

def predict(text):
    inputs = inf_tokenizer(text, return_tensors='pt', truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        logits = inf_model(**inputs).logits
    probs        = torch.softmax(logits, dim=-1).squeeze()
    predicted_id = probs.argmax().item()
    return {
        'intent'    : id2label[predicted_id],
        'confidence': round(probs[predicted_id].item(), 4),
    }

test_sentences = [
    'ابغى موعد عند طبيب عيون',
    'متى تجهز نتيجة التحليل',
    'وين قسم الطوارئ',
    'انتهت حبوبي وابغى وصفة',
    'هل المستشفى مفتوح الجمعة',
    'السلام عليكم',
    'شكرا مع السلامة',
]

print(f"{'Text':<40} {'Intent':<22} {'Confidence'}")
print('-' * 70)
for text in test_sentences:
    r = predict(text)
    print(f"{text:<40} {r['intent']:<22} {r['confidence']}")
```

Text                                     Intent                 Confidence
----------------------------------------------------------------------
ابغى موعد عند طبيب عيون                  book_appointment       0.932
متى تجهز نتيجة التحليل                   lab_results            0.8899
وين قسم الطوارئ                          department_info        0.9175
انتهت حبوبي وابغى وصفة                   prescription_info      0.9036
هل المستشفى مفتوح الجمعة                 working_hours          0.9042
السلام عليكم                              greeting               0.8615
شكرا مع السلامة                           goodbye                0.8278