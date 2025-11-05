# 🎯 DIRECT FIX CODE - Copy paste this in your notebook cell

# Step 1: Define arrhythmia classes (if not already defined)
arrhythmia_classes = {
    1: "Normal",
    2: "Ischemic changes (CAD)", 
    3: "Old Anterior Myocardial Infraction",
    4: "Old Inferior Myocardial Infraction",
    5: "Sinus tachycardy", 
    6: "Sinus bradycardy", 
    7: "Ventricular Premature Contraction (PVC)",
    8: "Supraventricular Premature Contraction",
    9: "Left Bundle branch block",
    10: "Right Bundle branch block",
    11: "1st Degree AtrioVentricular block",
    12: "2nd Degree AV block",
    13: "3rd Degree AV block",
    14: "Left Ventricle hypertrophy",
    15: "Atrial Fibrillation or Flutter",
    16: "Others"
}

# Step 2: REPLACE YOUR EXISTING KNN EVALUATION CELL WITH THIS CODE:

# Comprehensive evaluation for KNN Classifier
print("🔍 **KNN CLASSIFIER - COMPREHENSIVE EVALUATION**")
print("=" * 60)

# Get predictions
knn_train_pred = knnclassifier.predict(X_train)
knn_test_pred = knnclassifier.predict(X_test)

# Calculate comprehensive metrics
knn_train_metrics = calculate_comprehensive_metrics(y_train, knn_train_pred, "KNN_Train")
knn_test_metrics = calculate_comprehensive_metrics(y_test, knn_test_pred, "KNN_Test")

# Display detailed metrics
display_detailed_metrics(knn_train_metrics)
print("\n" + "="*70)
display_detailed_metrics(knn_test_metrics)

# 🔧 FIX: Get unique classes in test set and create corresponding class names
test_classes = sorted(np.unique(y_test))
test_class_names = [arrhythmia_classes.get(int(cls), f"Class_{int(cls)}") for cls in test_classes]

print(f"\n📋 **Classes present in test set:** {len(test_classes)}")
for i, cls in enumerate(test_classes):
    print(f"   {int(cls):2d}: {test_class_names[i]}")

# Plot confusion matrices with FIXED class names
print("\n📊 **CONFUSION MATRIX VISUALIZATION:**")
plot_confusion_matrix(knn_test_metrics['Confusion_Matrix'], test_class_names, "KNN Classifier", normalize=False)
plot_confusion_matrix(knn_test_metrics['Confusion_Matrix'], test_class_names, "KNN Classifier", normalize=True)

# 🎯 FIXED CLASSIFICATION REPORT - This line was causing the error
print("\n📋 **DETAILED CLASSIFICATION REPORT:**")
print(classification_report(y_test, knn_test_pred, target_names=test_class_names, zero_division=0))

# Add to comprehensive results
knn_summary = {
    'Model': 'KNN Classifier',
    'Train_Accuracy': knn_train_metrics['Accuracy'],
    'Test_Accuracy': knn_test_metrics['Accuracy'],
    'Test_Precision': knn_test_metrics['Precision_Weighted'],
    'Test_Recall': knn_test_metrics['Recall_Weighted'],
    'Test_F1_Score': knn_test_metrics['F1_Score_Weighted'],
    'Test_Specificity': knn_test_metrics['Specificity_Avg']
}

comprehensive_results = pd.concat([comprehensive_results, pd.DataFrame([knn_summary])], ignore_index=True)
print("\n✅ KNN evaluation completed and added to comprehensive results!")

# 📊 BONUS: Additional detailed analysis
print("\n🔍 **ADDITIONAL PERFORMANCE INSIGHTS:**")
print("=" * 50)

from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

# Per-class detailed metrics
precision, recall, f1, support = precision_recall_fscore_support(
    y_test, knn_test_pred, labels=test_classes, zero_division=0
)

print("📈 **PER-CLASS DETAILED METRICS:**")
for i, cls in enumerate(test_classes):
    print(f"Class {int(cls):2d} ({test_class_names[i][:20]:20s}): "
          f"Precision={precision[i]:.3f} | Recall={recall[i]:.3f} | "
          f"F1={f1[i]:.3f} | Support={support[i]:3d}")

# Class distribution in test set
print(f"\n📊 **TEST SET CLASS DISTRIBUTION:**")
unique, counts = np.unique(y_test, return_counts=True)
for cls, count in zip(unique, counts):
    cls_name = arrhythmia_classes.get(int(cls), f"Class_{int(cls)}")
    percentage = (count / len(y_test)) * 100
    print(f"   Class {int(cls):2d} ({cls_name[:25]:25s}): {count:3d} samples ({percentage:5.1f}%)")
