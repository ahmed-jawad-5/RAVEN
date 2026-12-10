import joblib
from sklearn.base import clone

import config
from attacker import prepare_data, load_split
from Model.preprocess import clean_text


def main():
    prepare_data()                       # data/train.csv bana deta hai agar nahi bani
    train = load_split("train")          # wahi 80% training data jo original model ka tha

    # Nayi cleaning: Cyrillic letters ko English mein badal kar saaf karo
    X_text = [clean_text(t, normalize_homoglyphs=True) for t in train["text"]]

    # Original model ki settings copy karo (sirf settings, training nahi)
    tfidf = clone(joblib.load(config.BASELINE_TFIDF_PATH))
    svm = clone(joblib.load(config.BASELINE_SVM_PATH))
    svm.set_params(random_state=config.SEED)   # har laptop par same result

    # Naya model train karo
    X = tfidf.fit_transform(X_text)
    svm.fit(X, train["label"])

    # Alag naam se save karo, purani files safe rahengi
    joblib.dump(tfidf, config.DEFENDED_TFIDF_PATH)
    joblib.dump(svm, config.DEFENDED_SVM_PATH)
    print("Saved svm_defended.pkl and tfidf_defended.pkl")


if __name__ == "__main__":
    main()