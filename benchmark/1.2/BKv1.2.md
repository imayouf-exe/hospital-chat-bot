PyTorch version : 2.11.0+cu128
GPU available   : True
GPU name        : Tesla T4

### Load Dataset

Total samples : 851
Intents       : 20

intent
book_appointment      75
working_hours         61
emergency             58
greeting              49
cancel_appointment    48
doctor_info           47
department_info       45
lab_results           45
goodbye               44
prescription_info     43
check_booking         41
home_care             36
complaint             35
visitor_info          34
insurance_info        33
billing_payment       33
patient_records       33
second_opinion        31
wait_time             30
blood_donation        30
Name: count, dtype: int64


![alt text](image.png)

Encode Labels and Split

Label map:
  0 -> billing_payment
  1 -> blood_donation
  2 -> book_appointment
  3 -> cancel_appointment
  4 -> check_booking
  5 -> complaint
  6 -> department_info
  7 -> doctor_info
  8 -> emergency
  9 -> goodbye
  10 -> greeting
  11 -> home_care
  12 -> insurance_info
  13 -> lab_results
  14 -> patient_records
  15 -> prescription_info
  16 -> second_opinion
  17 -> visitor_info
  18 -> wait_time
  19 -> working_hours

### Load Model and Train

```py
training_args = TrainingArguments(
    output_dir='./checkpoints',
    num_train_epochs=10,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    warmup_steps=50,
    weight_decay=0.01,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='f1_macro',
    greater_is_better=True,
    logging_steps=5,
    fp16=torch.cuda.is_available(),
```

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
1	    2.704077    	2.692605	0.239766    	0.152507
2   	2.154541    	2.003815	0.549708    	0.456385
3   	1.375098    	1.436792	0.736842    	0.689636
4   	0.907214    	1.048965	0.795322    	0.760438
5   	0.478482    	0.862744	0.818713    	0.800689
6   	0.486713    	0.751457	0.812865    	0.794703
7   	0.299713    	0.674219	0.853801    	0.847528
8	    0.186909    	0.638239	0.853801    	0.844279
9   	0.159686    	0.619286	0.871345    	0.863776
10  	0.148984    	0.615754	0.865497    	0.857005


### Evaluate

```py
results = trainer.evaluate()
print(f"Validation Accuracy : {results['eval_accuracy']:.4f}")
print(f"Validation F1 Macro : {results['eval_f1_macro']:.4f}")
```
Training Loss	Validation Loss	Epoch	Accuracy	F1 Macro
0.148984    	0.619286    	10  	0.871345	0.863776
Validation Accuracy : 0.8713
Validation F1 Macro : 0.8638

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

   billing_payment       0.88      1.00      0.93         7
    blood_donation       1.00      0.83      0.91         6
  book_appointment       0.75      1.00      0.86        15
cancel_appointment       1.00      1.00      1.00        10
     check_booking       1.00      1.00      1.00         8
         complaint       1.00      0.71      0.83         7
   department_info       0.90      1.00      0.95         9
       doctor_info       0.88      0.78      0.82         9
         emergency       1.00      0.83      0.91        12
           goodbye       0.89      0.89      0.89         9
          greeting       0.90      0.90      0.90        10
         home_care       0.80      0.57      0.67         7
    insurance_info       1.00      1.00      1.00         6
       lab_results       0.82      1.00      0.90         9
   patient_records       1.00      0.57      0.73         7
 prescription_info       0.64      1.00      0.78         9
    second_opinion       1.00      0.83      0.91         6
      visitor_info       0.57      0.57      0.57         7
         wait_time       1.00      0.67      0.80         6
     working_hours       0.92      0.92      0.92        12

          accuracy                           0.87       171
         macro avg       0.90      0.85      0.86       171
      weighted avg       0.89      0.87      0.87       171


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
ابغى موعد عند طبيب عيون                  book_appointment       0.9404
متى تجهز نتيجة التحليل                   lab_results            0.9464
وين قسم الطوارئ                          department_info        0.9294
انتهت حبوبي وابغى وصفة                   prescription_info      0.9256
هل المستشفى مفتوح الجمعة                 working_hours          0.9347
السلام عليكم                              greeting               0.9351
شكرا مع السلامة                           goodbye                0.9065