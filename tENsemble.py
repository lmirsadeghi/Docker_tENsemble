
import csv
import numpy as np
import pandas as pd
import argparse
import pdb
import warnings
from time import time
from sklearn import preprocessing
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from pprint import pprint
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.feature_selection import RFE
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
from catboost import CatBoostClassifier
from sklearn.utils import resample
from pprint import pprint
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from sklearn import metrics

def is_number(s):
    """
    Checks whether the input can be converted to a float or numeric.
    """
    try:
        float(s)
        return True
    except ValueError:
        pass

    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass

    return False


def get_binary_metrics(labels_true, labels_pred, scores=None):
    """
    Computes standard binary classification metrics:
    accuracy, precision, recall, f1, FPR, confusion matrix,
    average precision score, ROC AUC score.
    """
    accuracy = metrics.accuracy_score(labels_true, labels_pred)
    precision = metrics.precision_score(labels_true, labels_pred)
    recall = metrics.recall_score(labels_true, labels_pred)
    f1 = metrics.f1_score(labels_true, labels_pred)
    confusion_mat = metrics.confusion_matrix(labels_true, labels_pred).tolist()
    fpr = confusion_mat[0][1] / float(confusion_mat[0][1] + confusion_mat[0][0])

    if scores is not None:
        avg_precision = metrics.average_precision_score(labels_true, scores)
        roc_auc = metrics.roc_auc_score(labels_true, scores)
    else:
        avg_precision = 'NA'
        roc_auc = 'NA'

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'fpr': fpr,
        'confusion_matrix': confusion_mat,
        'average_precision': avg_precision,
        'roc_auc': roc_auc
    }



NA_VALUE = 0
np.random.seed(123)


def read_features(file_path):
    with open(file_path) as csvfile:
        features_dict = {}
        reader = csv.reader(csvfile, delimiter=',')
        next(reader, None)
        for row in reader:
            features_dict[row[0]] = [float(x) if is_number(x) else NA_VALUE for x in row[1:]]

    return features_dict


def read_samples(file_path):
    with open(file_path) as fid:
        samples = fid.readlines()
    return [x.strip() for x in samples]


def write_predictions(samples_name, labels, scores=None, features=None, labels_true=None, file_path='predictions.csv'):
    with open(file_path, 'w') as csvfile:
        writer = csv.writer(csvfile, delimiter=',', lineterminator='\n')
        writer.writerow(['Symbol', 'True Label', 'Predicted Label', 'Prediction Score', 'Features'])
        for i, sample in enumerate(samples_name):
            writer.writerow([sample, labels_true[i] if labels_true is not None else 'NA', labels[i],
                             float(scores[i]) if scores is not None else 'NA',
                             str(list(features[i])) if features is not None else 'NA'])


def prepare_data(features_file, train_pos_file, train_neg_file, test_file):
    features_dict = read_features(features_file)
    train_pos_samples = read_samples(train_pos_file)
    train_neg_samples = read_samples(train_neg_file)
    test_samples = read_samples(test_file)

    features_train = []
    labels_train = []
    final_train_sampels = []
    for sample in train_pos_samples:
        if sample in features_dict:
            final_train_sampels.append(sample)
            features_train.append(features_dict[sample])
            labels_train.append(1)

    for sample in train_neg_samples:
        if sample in features_dict:
            final_train_sampels.append(sample)
            features_train.append(features_dict[sample])
            labels_train.append(0)  # Change from -1 to 0 for standard binary classification

    features_test = []
    final_test_sampels = []
    for sample in test_samples:
        if sample in features_dict:
            final_test_sampels.append(sample)
            features_test.append(features_dict[sample])

    features_train = np.array(features_train)
    labels_train = np.array(labels_train)
    features_test = np.array(features_test)

    print('*** Statistics about Data ***')
    print('Number of positive training samples: {}'.format(np.sum(labels_train == 1)))
    print('Number of negative training samples: {}'.format(np.sum(labels_train == 0)))  # Changed -1 to 0
    print('Number of test samples: {}'.format(len(features_test)))

    return features_train, labels_train, features_test, final_train_sampels, final_test_sampels



def scale_featuers(features_train, features_test, scaler_name='MinMax'):
    if scaler_name.lower() == 'minmax':
        print('** Scaling Features with MinMax Scaler')
        scaler = preprocessing.MinMaxScaler()
    elif scaler_name.lower() == 'standard':
        print('** Scaling Features with Standard Scaler')
        scaler = preprocessing.StandardScaler()
    elif scaler_name in ('none', 'None', None):
        return features_train, features_test
    else:
        raise ValueError('The scaler {} is not supported'.format(scaler_name))

    features_train = scaler.fit_transform(features_train)
    features_test = scaler.transform(features_test)

    return features_train, features_test


def add_noise_to_scores(scores, noise_level=0.0001):
    """
    Adds small noise to the scores to differentiate identical scores.
    """
    noise = np.random.uniform(-noise_level, noise_level, size=scores.shape)
    return scores + noise



from imblearn.under_sampling import TomekLinks

def apply_sampling(features_train, labels_train, sampling_strategy = 'smote'):
    if sampling_strategy == 'smote':
        print('** Applying SMOTE for oversampling')
        smote = SMOTE(sampling_strategy='auto', random_state=123)
        features_train_balanced, labels_train_balanced = smote.fit_resample(features_train, labels_train)

    elif sampling_strategy == 'undersample':
        print('** Applying Random UnderSampling')
        undersample = RandomUnderSampler(sampling_strategy='auto', random_state=123)
        features_train_balanced, labels_train_balanced = undersample.fit_resample(features_train, labels_train)

    elif sampling_strategy == 'tomek':
        print('** Applying tomek UnderSampling')
        tomek = TomekLinks(sampling_strategy='auto')
        features_train_balanced, labels_train_balanced = tomek.fit_resample(features_train, labels_train)


    elif sampling_strategy == 'none':
        print('** No sampling applied, returning original data')
        features_train_balanced, labels_train_balanced = features_train, labels_train

    else:
        raise ValueError('Unsupported sampling strategy {}'.format(sampling_strategy))

    return features_train_balanced, labels_train_balanced




def get_random_baselines(labels_train):
    pos_fraction = np.sum(labels_train==1) / float(len(labels_train))

    random_guess = {}
    random_guess['accuracy'] = 0.5
    random_guess['precision'] = pos_fraction
    random_guess['recall'] = 0.5
    random_guess['f1'] = 2 * (random_guess['precision'] * random_guess['recall'])/(random_guess['precision'] + random_guess['recall'])
    print('** Random Guess:')
    print(random_guess)

    weighted_guess = {}
    weighted_guess['accuracy'] = pos_fraction ** 2 + (1-pos_fraction) ** 2
    weighted_guess['precision'] = pos_fraction
    weighted_guess['recall'] = pos_fraction
    weighted_guess['f1'] = 2 * (weighted_guess['precision'] * weighted_guess['recall'])/(weighted_guess['precision'] + weighted_guess['recall'])
    print('** Weighted Guess:')
    print(weighted_guess)

    majority_guess = {}
    majority_guess['accuracy'] = 1 - pos_fraction
    majority_guess['precision'] = 0
    majority_guess['recall'] = 0
    majority_guess['f1'] = 0
    print('** Majority Guess:')
    print(majority_guess)
    print



def fit_lr(features_train, labels_train, refit, cv=3):
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {'C': [0.1, 1, 10, 100], 'penalty': ['l1', 'l2'], 'solver': ['liblinear', 'saga'], 'max_iter': [5000]}
    lr = LogisticRegression(class_weight='balanced', random_state=0, solver='saga', max_iter=5000)
    clf = GridSearchCV(lr, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)

    cv_results = clf.cv_results_

    print("\n**** Result of Cross-Validation for LR ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best LR Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    return clf.best_estimator_

def fit_gb(features_train, labels_train, refit, cv=3):
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1], 'max_depth': [3, 5, 7]}
    gb = GradientBoostingClassifier(random_state=0)
    clf = GridSearchCV(gb, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)
    cv_results = clf.cv_results_

    print("\n**** Result of Cross-Validation for Gradient Boosting ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best Gradient Boosting Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print
    return clf.best_estimator_

def fit_knn(features_train, labels_train, refit, cv=3):
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance'], 'p': [1, 2]}
    knn = KNeighborsClassifier()
    clf = GridSearchCV(knn, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)
    cv_results = clf.cv_results_


    print("\n**** Result of Cross-Validation for KNN ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best KNN Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    return clf.best_estimator_

def fit_dt(features_train, labels_train, refit, cv=3):
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {'max_depth': [None, 10, 20, 30], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]}
    dt = DecisionTreeClassifier(class_weight='balanced', random_state=0)
    clf = GridSearchCV(dt, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)

    cv_results = clf.cv_results_
    # print("** All results of the grid search:")
    # pprint(cv_results)

    print("\n**** Result of Cross-Validation for Decision Tree ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best Decision Tree Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)
    return clf.best_estimator_

def fit_nb(features_train, labels_train, refit, cv=3):
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    nb = GaussianNB()
    clf = GridSearchCV(nb, {}, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)
    cv_results = clf.cv_results_
    # print("** All results of the grid search:")
    # pprint(cv_results)

    print("\n**** Result of Cross-Validation for NB ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best NB Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)

    return clf.best_estimator_

def fit_catboost(features_train, labels_train, refit, cv=3):
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {'n_estimators': [100, 500], 'learning_rate': [0.01, 0.1], 'depth': [6, 8, 10]}
    catboost = CatBoostClassifier(thread_count=-1, random_state=0, silent=True)
    clf = GridSearchCV(catboost, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)
    cv_results = clf.cv_results_
    # print("** All results of the grid search:")
    # pprint(cv_results)

    print("\n**** Result of Cross-Validation for catboost ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best catboost Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)

    return clf.best_estimator_

def fit_xgb(features_train, labels_train, refit, cv=3):
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {'learning_rate': [0.01, 0.1], 'n_estimators': [100, 200], 'max_depth': [3, 5]}
    xgb = XGBClassifier(eval_metric='logloss', random_state=0)
    clf = GridSearchCV(xgb, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)

    cv_results = clf.cv_results_
    # print("** All results of the grid search:")
    # pprint(cv_results)

    print("\n**** Result of Cross-Validation for XGboost ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best XGboost Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)
    return clf.best_estimator_

#def fit_ada(features_train, labels_train, refit, cv=3):
    #np.random.seed(123)
    #scoring = ['accuracy', 'f1', 'precision', 'recall']
    #param_grid = {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1]}
    #ada = AdaBoostClassifier(random_state=0)
    #clf = GridSearchCV(ada, param_grid, scoring=scoring, cv=cv, refit=refit)
    #clf = clf.fit(features_train, labels_train)

    #cv_results = clf.cv_results_
    # print("** All results of the grid search:")
    # pprint(cv_results)

    #print("\n**** Result of Cross-Validation for adaboost ****")
    #for scorer in sorted(scoring):
        #print('** Best Validation Results if metric is {}:'.format(scorer))
        #best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        #print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    #print

    #print('** Best ada boost Model found by grid search on {}:'.format(refit))
    #print(clf.best_estimator_)
    #print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)

    return clf.best_estimator_

def fit_rf(features_train, labels_train, refit, cv):
    """
    Fits a Random Forest classifier
    """
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {'n_estimators': [10, 50, 100],
                  'max_features': ['sqrt'],
                'min_samples_leaf' : [1, 5, 10]}
    rf = RandomForestClassifier(n_jobs=-1, oob_score=True, class_weight='balanced_subsample', random_state=0)
    clf = GridSearchCV(rf, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)

    cv_results = clf.cv_results_
    # print("** All results of the grid search:")
    # pprint(cv_results)

    print("\n**** Result of Cross-Validation for Random Forest ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best Random Forest Model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)

    return clf.best_estimator_


def fit_svm(features_train, labels_train, refit, cv=3):
    """
    Fits an SVM classifier
    """
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    # param_grid = {'C': np.logspace(-2, 2, 5),
    #             'kernel': ['linear', 'rbf']}
    # clf = GridSearchCV(SVC(class_weight='balanced'), param_grid, scoring=scoring, cv=cv, refit=refit)
    param_grid = {'C': np.logspace(-2, 2, 5),
                'gamma': [0.0005, 0.001, 0.005, 0.01, 0.1]}

    svm = SVC(kernel='rbf', class_weight='balanced', probability=False, random_state=0)
    clf = GridSearchCV(svm, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)

    cv_results = clf.cv_results_

    print("\n**** Result of Cross-Validation for SVM ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best SVM model found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)

    return clf.best_estimator_


def fit_nn(features_train, labels_train, refit, cv=3):
    """
    Fits a Neural Network classifier (MLP)
    """
    np.random.seed(123)
    scoring = ['accuracy', 'f1', 'precision', 'recall']
    param_grid = {
        'hidden_layer_sizes': [(10,), (10, 10), (10, 10, 10), (20, 20)],
        'max_iter': [1000],  # Increase max_iter to allow more iterations
        'activation': ['relu', 'logistic', 'tanh'],
        'tol': [1e-4],  # Increase tolerance for early stopping
    }
    nn = MLPClassifier(solver='adam', early_stopping=False, random_state=0)
    clf = GridSearchCV(nn, param_grid, scoring=scoring, cv=cv, refit=refit)
    clf = clf.fit(features_train, labels_train)

    cv_results = clf.cv_results_
    # print("** All results of the grid search:")
    # pprint(cv_results)

    print("\n**** Result of Cross-Validation for Neural Network ****")
    for scorer in sorted(scoring):
        print('** Best Validation Results if metric is {}:'.format(scorer))
        best_index = np.nonzero(cv_results['rank_test_%s' % scorer] == 1)[0][0]
        print({x: cv_results['mean_test_%s' % x][best_index] for x in sorted(scoring)})
        # best_score = cv_results['mean_test_%s' % scorer][best_index]
    print

    print('** Best Neural Network found by grid search on {}:'.format(refit))
    print(clf.best_estimator_)
    print

    # clf = CalibratedClassifierCV(clf.best_estimator_)
    # clf.fit(features_train, labels_train)

    return clf.best_estimator_

def cross_validate_model(clf, features_train, labels_train, cv, shuffle=False, random_state=None):
    skf = StratifiedKFold(n_splits=cv, shuffle=shuffle, random_state=random_state)
    cv_results = []

    for train_index, valid_index in skf.split(features_train, labels_train):
        X_train, X_valid = features_train[train_index], features_train[valid_index]
        y_train, y_valid = labels_train[train_index], labels_train[valid_index]

        clf.fit(X_train, y_train)

        if clf.__class__.__name__ == 'SVC':
            decision_values = clf.decision_function(X_valid)
            y_prob_valid = 1 / (1 + np.exp(-decision_values))
        else:
            y_prob_valid = clf.predict_proba(X_valid)[:, clf.classes_ == 1][:, 0]

        y_pred_valid = np.where(y_prob_valid > 0.5, 1, -1)
        metrics = get_binary_metrics(y_valid == 1, y_pred_valid == 1, scores=y_prob_valid)
        cv_results.append(metrics)

    return cv_results

def repeated_cross_validate_model(clf, features_train, labels_train, cv, repeats, random_state=None):
    all_results = []

    for i in range(repeats):
        print(f"Running cross-validation repetition {i + 1}/{repeats}...")
        cv_results = cross_validate_model(clf, features_train, labels_train, cv=cv, shuffle=True, random_state=random_state)
        all_results.extend(cv_results)

    return all_results

def compute_mean_std(cv_results):
    metrics = cv_results[0].keys()  # Get the list of metrics (e.g., accuracy, F1, precision, recall)
    mean_std_results = {}

    for metric in metrics:
        values = [result[metric] for result in cv_results]
        mean_std_results[f'mean_{metric}'] = np.mean(values)
        mean_std_results[f'std_{metric}'] = np.std(values)

    return mean_std_results


def save_results_to_csv(results, file_path='repeated_cv_results.csv'):
    df = pd.DataFrame(results)
    df.to_csv(file_path, index=False)
    print(f"Results saved to {file_path}")



def cross_validate_models(clfs, features_train, labels_train, cv, shuffle=False, random_state=None):
    skf = StratifiedKFold(n_splits=cv, shuffle=shuffle, random_state=random_state)
    cv_results = []
    for train_index, valid_index in skf.split(features_train, labels_train):
        X_train, X_valid = features_train[train_index], features_train[valid_index]
        y_train, y_valid = labels_train[train_index], labels_train[valid_index]
        for clf in clfs:
            clf.fit(X_train, y_train)
        y_pred_valid, y_prob_valid = predict_models(clfs, X_valid)
        cv_results.append(get_binary_metrics(y_valid==1, y_pred_valid==1, scores=y_prob_valid))

    avg_cv_results = dict()
    for metric in cv_results[0].keys():
        avg_cv_results[metric] = np.mean([res[metric] for res in cv_results])

    return avg_cv_results


def predict_models(clfs, X_test):
    y_prob_test = []
    for clf in clfs:
        if clf.__class__.__name__ == 'SVC':
            decision_values = clf.decision_function(X_test)
            y_prob_test.append(1 / (1 + np.exp(-decision_values)))
        else:
            y_prob_test.append(clf.predict_proba(X_test)[:, clf.classes_==1][:, 0])

    y_prob_test = np.vstack(y_prob_test).mean(axis=0)
    y_pred_test = np.where(y_prob_test > 0.5, 1, -1)
    return y_pred_test, y_prob_test



def main(args):
    # Prepare data
    features_train, labels_train, features_test, train_samples, test_samples = prepare_data(
        args.features_file, args.train_pos, args.train_neg, args.test
    )

    # Apply sampling and scaling
    features_train, labels_train = apply_sampling(features_train, labels_train)
    get_random_baselines(labels_train)
    features_train, features_test = scale_featuers(features_train, features_test, scaler_name=args.scaler)

    print("** Fitting classifiers to the training set")
    t0 = time()


    # Dictionary to store classifiers
    classifiers = {}
    try:
        classifiers['RandomForest'] = fit_rf(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting Random Forest: {e}")

    try:
        classifiers['SVM'] = fit_svm(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting SVM: {e}")

    try:
        classifiers['NeuralNetwork'] = fit_nn(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting Neural Network: {e}")

    try:
        classifiers['LogisticRegression'] = fit_lr(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting Logistic Regression: {e}")

    try:
        classifiers['GradientBoosting'] = fit_gb(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting Gradient Boosting: {e}")

    try:
        classifiers['KNN'] = fit_knn(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting KNN: {e}")

    try:
        classifiers['DecisionTree'] = fit_dt(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting Decision Tree: {e}")

    try:
        classifiers['NaiveBayes'] = fit_nb(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting Naive Bayes: {e}")

    try:
        classifiers['CatBoost'] = fit_catboost(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting CatBoost: {e}")

    try:
        classifiers['XGBoost'] = fit_xgb(features_train, labels_train, refit=args.metric, cv=args.cv)
    except Exception as e:
        print(f"Error fitting XGBoost: {e}")

    #try:
        #classifiers['AdaBoost'] = fit_ada(features_train, labels_train, refit=args.metric, cv=args.cv)
    #except Exception as e:
        #print(f"Error fitting AdaBoost: {e}")

    # Define Base Models for Stacking
    #base_estimators = [
        #('rf', classifiers['RandomForest']),
        #('svm', classifiers['SVM']),
        #('nn', classifiers['NeuralNetwork']),
        #('gb', classifiers['GradientBoosting']),
    #]
    try:
        # Stacking Ensemble with Logistic Regression as meta-model
        stacking_model = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(max_iter=500, random_state=42),
            cv=args.cv
        )
        stacking_model.fit(features_train, labels_train)
        classifiers['Stacking'] = stacking_model
    except Exception as e:
        print(f"Error fitting Stacking Model: {e}")

    try:
        # Bagging Ensemble with Decision Tree as base model
        bagging_model = BaggingClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=10,
            random_state=42,
            n_jobs=-1
        )
        bagging_model.fit(features_train, labels_train)
        classifiers['Bagging'] = bagging_model
    except Exception as e:
        print(f"Error fitting Bagging Model: {e}")

    # Perform repeated cross-validation and compute mean/std for each model
    
    print("DEBUG: cv =", args.cv, "cv_repeats =", args.cv_repeats)
    results = []
    for clf_name, clf in classifiers.items():
        print(f"\n** Repeated Cross-Validation Results for {clf_name}:")
        all_cv_results = repeated_cross_validate_model(clf, features_train, labels_train, cv=args.cv, repeats=args.cv_repeats, random_state=123)
        mean_std_results = compute_mean_std(all_cv_results)
        mean_std_results['model'] = clf_name
        results.append(mean_std_results)

        # Print mean and std for each metric
        for metric, value in mean_std_results.items():
            if metric != 'model':
                print(f"{metric}: {value:.4f}")

    print("** Finished training classifiers in %0.3fs" % (time() - t0))

    # Save results to a CSV file
    save_results_to_csv(results, file_path='repeated_cv_results.csv')

    # Save predictions for each classifier
    for clf_name, clf in classifiers.items():
        if clf:
            # Predictions on training data
            labels_pred_train = clf.predict(features_train)
            scores_pred_train = (
                clf.predict_proba(features_train)[:, 1] if hasattr(clf, "predict_proba") else None
            )
            write_predictions(
                train_samples,
                labels_pred_train,
                scores_pred_train,
                features_train,
                labels_true=labels_train,
                file_path=f'{args.output_file}_{clf_name}_train.csv'
            )

            # Predictions on test data
            labels_pred_test = clf.predict(features_test)
            scores_pred_test = (
                clf.predict_proba(features_test)[:, 1] if hasattr(clf, "predict_proba") else None
            )
            write_predictions(
                test_samples,
                labels_pred_test,
                scores_pred_test,
                features_test,
                labels_true=None,
                file_path=f'{args.output_file}_{clf_name}_test.csv'
            )

    print("** Results saved for all classifiers.")

    # Create ensemble of classifiers
    clfs = [clf for clf in classifiers.values() if clf is not None]

    print("** Predicting the genes class on the train set using Ensemble of All Models")
    labels_pred, scores_pred = predict_models(clfs, features_train)
    scores_pred = add_noise_to_scores(scores_pred)
    write_predictions(train_samples, labels_pred, scores_pred, features_train, labels_true=labels_train, file_path='{}_train.csv'.format(args.output_file))
    print('** Results of best estimator on training data')
    pprint(get_binary_metrics(labels_train==1, labels_pred==1, scores=scores_pred))
    print

    print("** Repeating cross-validation for Ensemble of All Models on training data for {} times".format(args.cv_repeats))
    np.random.seed(123)
    cv_results = []
    for _ in range(args.cv_repeats):
        cv_results.append(cross_validate_models(clfs, features_train, labels_train, cv=args.cv, shuffle=True, random_state=None))

    avg_cv_results = dict()
    std_cv_results = dict()
    for metric in cv_results[0].keys():
        avg_cv_results[metric] = np.mean([res[metric] for res in cv_results])
        std_cv_results[metric] = np.std([res[metric] for res in cv_results])
    print('** Average results for cross validation of the best estimator on training data')
    pprint(avg_cv_results)
    print('** Standard Deviation of results for cross validation of the best estimator on training data')
    pprint(std_cv_results)
    print

    print("** Predicting the genes class on the test set using Ensemble of All Models")
    labels_pred, scores_pred = predict_models(clfs, features_test)
    scores_pred = add_noise_to_scores(scores_pred)
    print("** number of positive predictions on the test set = {}".format(np.sum(labels_pred == 1)))

    write_predictions(test_samples, labels_pred, scores_pred, features_test, file_path='{}_test.csv'.format(args.output_file))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Ensemble classifier for gene classification.')
    parser.add_argument('-f', '--features_file', action='store', default='Final_features.csv',
                        help='Path to the stored features file [%(default)s]')
    parser.add_argument('-tp', '--train_pos', action='store', default='gene_list_positive.txt',
                        help='Path to the train data file [%(default)s]')
    parser.add_argument('-tn', '--train_neg', action='store', default='gene_list_negative.txt',
                        help='Path to the train data file [%(default)s]')
    parser.add_argument('-ts', '--test', action='store', default='Homo_sapiens.gene_info-Testing-Data.txt',
                        help='Path to the test data file [%(default)s]')
    parser.add_argument('-o', '--output_file', action='store', default='pred_output',
                        help='Path to the output file for predictions [%(default)s]')
    parser.add_argument('-s', '--scaler', action='store', default='MinMax',
                        help='Scaler used for feature scaling [%(default)s]')
    parser.add_argument('-m', '--metric', action='store', default='f1',
                        help='Metric used for finding the best parameters by grid search [%(default)s]')
    parser.add_argument('-cv', '--cv', action='store', default=10, type=int,  # افزایش تعداد foldها به 10
                        help='number of cross-validation splits [%(default)s]')
    parser.add_argument('-cvr', '--cv_repeats', action='store', default=50, type=int,  # افزایش تعداد تکرارها به 200
                        help='number of cross-validation repeats [%(default)s]')
    args = parser.parse_args()
    main(args)