import numpy as np 
import joblib 
import os 
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report,roc_auc_score,confusion_matrix)

MODEL_SAVE_PATH=r"D:\Insurance_fraud_detection\models\fraud_scorer.pkl"

def build_scorer():
    return GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )

def train_scorer(features,labels):
    X_train,X_test,y_train,y_test=train_test_split(
        features,labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print("training fraud risk scorer:-")
    clf=build_scorer()
    clf.fit(X_train,y_train)

    #evaluate
    y_pred=clf.predict(X_test)
    y_pred_prob=clf.predict_proba(X_test)[:,1]

    print("\n--Classification Report--")
    print(classification_report(y_test,y_pred,target_names=['Legitimate','Fraud']))

    auc=roc_auc_score(y_test,y_pred_prob)
    print(f"AUC-ROC score:{auc:.4f}")

    print("\n--Confusion Matrix--")
    cm=confusion_matrix(y_test,y_pred)
    print(f"True Negative(legit correct):{cm[0][0]}")
    print(f"False Positive(legit correct):{cm[0][1]}")
    print(f"False Negative(legit correct):{cm[1][0]}")
    print(f"True Positive(legit correct):{cm[1][1]}")

    #save model 
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH),exist_ok=True)
    joblib.dump(clf,MODEL_SAVE_PATH)
    print(f"Scorer saved to {MODEL_SAVE_PATH}")

    return clf

#predict single claim 
def predict_fraud(clf,tampering_score,severity_score,claimed_amount,estimated_cost,duplicate_flag):
    #cost discrepancy ratio
    if estimated_cost>0:
        cost_gap=(claimed_amount-estimated_cost)/estimated_cost
    else:
        cost_gap=0.0

    features=np.array([[
        tampering_score,
        severity_score,
        claimed_amount,
        estimated_cost,
        cost_gap,
        duplicate_flag
    ]])  

    fraud_prob=clf.predict_proba(features)[0][1]
    fraud_score=round(fraud_prob*100,2)
    is_fraud=fraud_score>=50

    print(f"\n── Fraud Analysis Result ──")
    print(f"Tampering Score  : {tampering_score:.2f}")
    print(f"Severity Score   : {severity_score:.2f}")
    print(f"Claimed Amount   : {claimed_amount}")
    print(f"Estimated Cost   : {estimated_cost}")
    print(f"Cost Gap         : {cost_gap:.2f}x")
    print(f"Duplicate Flag   : {duplicate_flag}")
    print(f"──────────────────────────")
    print(f"Fraud Risk Score : {fraud_score} / 100")
    print(f"Verdict          : {'🚨 FRAUD' if is_fraud else '✅ LEGITIMATE'}")

    return fraud_score, is_fraud 

#generate the data cause we dont have prelabeled fraud/legit claim records 
#generate realistic synthetic data 
def generate_synthetic_data(n_samples=2000):
    np.random.seed(42)
    n_fraud = n_samples // 3
    n_legit = n_samples - n_fraud

    # Legitimate — varied realistic values
    legit = np.column_stack([
        np.random.uniform(0.0, 0.45, n_legit),    # tampering
        np.random.uniform(0.3, 0.95, n_legit),    # severity
        np.random.uniform(10000, 150000, n_legit), # claimed
        np.random.uniform(9000, 140000, n_legit),  # estimated
        np.random.uniform(-0.1, 0.3, n_legit),    # cost gap
        np.zeros(n_legit)                          # no duplicate
    ])

    # Fraudulent — high tampering OR high cost gap OR duplicate
    fraud = np.column_stack([
        np.random.uniform(0.55, 1.0, n_fraud),    # high tampering
        np.random.uniform(0.0, 0.35, n_fraud),    # low damage
        np.random.uniform(80000, 300000, n_fraud), # high claimed
        np.random.uniform(5000, 40000, n_fraud),   # low estimated
        np.random.uniform(0.8, 6.0, n_fraud),     # high cost gap
        np.random.choice([0, 1], n_fraud,
                         p=[0.3, 0.7])             # often duplicate
    ])

    features = np.vstack([legit, fraud])
    labels   = np.array([0] * n_legit + [1] * n_fraud)

    idx = np.random.permutation(len(labels))
    return features[idx], labels[idx]

if __name__=="__main__":
    print("generating synthetic training data..")
    X,y=generate_synthetic_data(n_samples=1000)
    print(f"samples-Legit:{sum(y==0)}|fraud:{sum(y==1)}")

    clf=train_scorer(X,y)

    #test with sample fraud claim 
    print("testing with sample claim...")
    predict_fraud(
        clf,
        tampering_score=0.89,
        severity_score=0.12,
        claimed_amount=150000,
        estimated_cost=20000,
        duplicate_flag=1
    )

    #test sample with legit claim 
    predict_fraud(
        clf,
        tampering_score=0.05,
        severity_score=0.60,
        claimed_amount=55000,
        estimated_cost=50000,
        duplicate_flag=0
    )
