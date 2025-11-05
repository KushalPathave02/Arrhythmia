# Complete Classification Report Fix Code
# This code handles the ValueError: Number of classes mismatch

import numpy as np
from sklearn.metrics import classification_report

# Step 1: Define the complete arrhythmia classes dictionary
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

# Step 2: Function to get dynamic class names for classification report
def get_dynamic_class_names(y_true, y_pred, class_dict):
    """
    Get class names that match the actual classes present in predictions
    
    Parameters:
    y_true: True labels
    y_pred: Predicted labels
    class_dict: Dictionary mapping class numbers to names
    
    Returns:
    tuple: (unique_classes, corresponding_class_names)
    """
    # Get unique classes from both true and predicted labels
    unique_classes = sorted(np.unique(np.concatenate([y_true, y_pred])))
    
    # Map class numbers to names
    class_names = []
    for cls in unique_classes:
        class_name = class_dict.get(int(cls), f"Class_{int(cls)}")
        class_names.append(class_name)
    
    return unique_classes, class_names

# Step 3: Fixed KNN Evaluation Code
def evaluate_knn_with_fixed_classification_report(knnclassifier, X_train, X_test, y_train, y_test):
    """
    Complete KNN evaluation with fixed classification report
    """
    print("🔍 **KNN CLASSIFIER - COMPREHENSIVE EVALUATION**")
    print("=" * 60)
    
    # Get predictions
    knn_train_pred = knnclassifier.predict(X_train)
    knn_test_pred = knnclassifier.predict(X_test)
    
    # Calculate comprehensive metrics (assuming function exists)
    try:
        knn_train_metrics = calculate_comprehensive_metrics(y_train, knn_train_pred, "KNN_Train")
        knn_test_metrics = calculate_comprehensive_metrics(y_test, knn_test_pred, "KNN_Test")
        
        # Display detailed metrics
        display_detailed_metrics(knn_train_metrics)
        print("\n" + "="*70)
        display_detailed_metrics(knn_test_metrics)
    except NameError:
        print("⚠️ Helper functions not found. Using basic metrics...")
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        train_acc = accuracy_score(y_train, knn_train_pred)
        test_acc = accuracy_score(y_test, knn_test_pred)
        
        print(f"📊 Train Accuracy: {train_acc:.4f}")
        print(f"📊 Test Accuracy: {test_acc:.4f}")
    
    # FIXED: Get dynamic class names based on actual test data
    test_classes, test_class_names = get_dynamic_class_names(y_test, knn_test_pred, arrhythmia_classes)
    
    print(f"\n📋 **Classes present in test set:** {len(test_classes)}")
    for i, cls in enumerate(test_classes):
        print(f"   {int(cls):2d}: {test_class_names[i]}")
    
    # Plot confusion matrices (if function exists)
    try:
        print("\n📊 **CONFUSION MATRIX VISUALIZATION:**")
        plot_confusion_matrix(knn_test_metrics['Confusion_Matrix'], test_class_names, "KNN Classifier", normalize=False)
        plot_confusion_matrix(knn_test_metrics['Confusion_Matrix'], test_class_names, "KNN Classifier", normalize=True)
    except NameError:
        print("⚠️ Confusion matrix plotting function not available")
    
    # FIXED: Classification Report with correct target names
    print("\n📋 **DETAILED CLASSIFICATION REPORT:**")
    print("=" * 50)
    
    # This is the FIXED line that prevents the error
    report = classification_report(
        y_test, 
        knn_test_pred, 
        target_names=test_class_names,  # Use dynamic class names
        zero_division=0,
        digits=4
    )
    print(report)
    
    # Additional detailed per-class analysis
    print("\n🔍 **PER-CLASS PERFORMANCE ANALYSIS:**")
    print("=" * 50)
    
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, knn_test_pred, labels=test_classes, zero_division=0
    )
    
    for i, cls in enumerate(test_classes):
        print(f"Class {int(cls):2d} ({test_class_names[i][:25]:25s}): "
              f"Precision={precision[i]:.3f}, Recall={recall[i]:.3f}, "
              f"F1={f1[i]:.3f}, Support={support[i]}")
    
    return {
        'test_classes': test_classes,
        'test_class_names': test_class_names,
        'classification_report': report
    }

# Step 4: Alternative simple fix for existing code
def simple_classification_report_fix(y_test, y_pred):
    """
    Simple one-liner fix for classification report
    """
    # Get unique classes and their names
    unique_classes = sorted(np.unique(y_test))
    dynamic_class_names = [arrhythmia_classes.get(int(cls), f"Class_{int(cls)}") for cls in unique_classes]
    
    # Generate report with correct class names
    report = classification_report(
        y_test, 
        y_pred, 
        target_names=dynamic_class_names, 
        zero_division=0
    )
    
    return report

# Step 5: Usage example
if __name__ == "__main__":
    print("🔧 **CLASSIFICATION REPORT FIX LOADED**")
    print("=" * 50)
    print("📝 Usage:")
    print("1. Use evaluate_knn_with_fixed_classification_report() for complete evaluation")
    print("2. Use simple_classification_report_fix() for quick fix")
    print("3. Use get_dynamic_class_names() to get proper class names")
    print("\n✅ All functions ready to use!")
