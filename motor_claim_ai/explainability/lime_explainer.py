"""LIME - MODEL-AGNOSTIC local surrogate explanations (Ribeiro et al. 2016)."""
import numpy as np
from lime import lime_image, lime_tabular
import config
from models import claim_routing
from models.claim_routing import FEATURES, LABELS, to_matrix
from explainability.shap_explainer import claims, split

def image(model, x224, class_idx, num_samples=300):
    from scipy.special import softmax
    from skimage.segmentation import slic
    fn = lambda b: softmax(model.predict(np.asarray(b, np.float32), batch_size=50, verbose=0), axis=1)
    ex = lime_image.LimeImageExplainer(random_state=0)
    seg = lambda im: slic(im.astype(np.uint8), n_segments=40, compactness=12, start_label=0)
    exp = ex.explain_instance(x224.astype(np.double), fn, labels=(class_idx,), top_labels=None,
                              hide_color=0, num_samples=num_samples, segmentation_fn=seg, random_seed=0)
    weights = dict(exp.local_exp[class_idx])
    attr = np.zeros(exp.segments.shape, np.float32)
    for s, w in weights.items():
        attr[exp.segments == s] = w
    return dict(attribution=attr, segments=int(exp.segments.max() + 1), num_samples=num_samples,
                surrogate_r2=float(exp.score), intercept=float(exp.intercept[class_idx]))

_tab = {}
def tabular(claim: dict, model_name="random_forest", class_name=None, num_samples=2000):
    if model_name not in _tab:
        X = to_matrix(claims())[split()["train"]]
        _tab[model_name] = lime_tabular.LimeTabularExplainer(
            X, feature_names=[LABELS[f] for f in FEATURES], class_names=config.TRACKS,
            discretize_continuous=True, random_state=0)
    m = claim_routing.load(model_name)
    x = to_matrix(claim_routing.from_dict(claim))[0]
    probs = claim_routing.predict_proba(claim, model_name)
    cls = class_name or max(probs, key=probs.get); k = config.TRACKS.index(cls)
    exp = _tab[model_name].explain_instance(x, m.predict_proba, labels=(k,), num_features=10,
                                            num_samples=num_samples)
    return dict(model=model_name, class_name=cls, probabilities=probs, intercept=float(exp.intercept[k]),
                local_prediction=float(exp.local_pred[0]), surrogate_r2=float(exp.score),
                rules=[dict(rule=r, weight=float(w)) for r, w in exp.as_list(label=k)])
