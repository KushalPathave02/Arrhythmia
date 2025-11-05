# 🎯 COMPLETE FIXED KNN EVALUATION CODE
# Copy-paste this EXACT code in your notebook cell to replace the error-causing code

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

# Plot confusion matrices - FIXED: Use test_class_names instead of class_names
print("\n📊 **CONFUSION MATRIX VISUALIZATION:**")
plot_confusion_matrix(knn_test_metrics['Confusion_Matrix'], test_class_names, "KNN Classifier", normalize=False)
plot_confusion_matrix(knn_test_metrics['Confusion_Matrix'], test_class_names, "KNN Classifier", normalize=True)

# Classification Report - FIXED: Use test_class_names instead of class_names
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
