import json
import numpy as np
import pandas as pd
import pickle as pkl
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
from sklearn.utils.parallel import Parallel, delayed

from fluxgapfill.models import get_model_class
from fluxgapfill.predictors import (
    parse_predictors,
    check_predictors_present,
    add_all_predictors
)


def _train_one_fold(i, train_set, valid_set, ModelClass, predictor_subset,
                    inner_cv, n_iter, log_metrics, model_dir,
                    overwrite_existing_models, inner_n_jobs,
                    sampling_pmf=None, seed=None, model_kwargs=None):
    """Train and evaluate a single fold. Called in parallel."""
    model_path = model_dir / f"model{i+1}.pkl"
    already_trained = model_path.exists() and not overwrite_existing_models
    if already_trained:
        with model_path.open("rb") as f:
            model_obj = pkl.load(f)
    else:
        # model_kwargs only reach the sequence (FluxBERT) models.
        extra = (dict(model_kwargs or {})
                 if getattr(ModelClass, 'is_gpu_sequence', False) else {})
        model_obj = ModelClass(predictor_subset=predictor_subset,
                               cv=inner_cv, n_iter=n_iter,
                               inner_n_jobs=inner_n_jobs, **extra)
        # Pass sampling_pmf only to sequence models (they alone accept it)
        fit_kwargs = {}
        if sampling_pmf is not None and getattr(ModelClass, 'accepts_sampling_pmf', False):
            fit_kwargs['sampling_pmf'] = sampling_pmf
        if seed is not None and getattr(ModelClass, 'accepts_seed', False):
            fit_kwargs['seed'] = seed + i
        if getattr(ModelClass, 'accepts_valid_set', False):
            fit_kwargs['valid_set'] = valid_set
        model_obj.fit(train_set, train_set['FCH4'], **fit_kwargs)
        model_obj.save(model_path)

    fold_scores = {}
    for metric in log_metrics:
        fold_scores[metric] = model_obj.evaluate(valid_set, valid_set['FCH4'], metric)

    return fold_scores


def train(
        sites,
        data_dir,
        models,
        predictors=None,
        predictors_paths=None,
        inner_cv=5,
        n_iter=20,
        log_metrics=["pr2", "nmae"],
        overwrite_existing_models=False,
        n_jobs=-1,
        seed=1000,
        model_kwargs=None,
        **kwargs
):
    """
    Train models using predictors on sites.

    Args:
        sites (list<str>): Comma-separated list of site IDs to train on.
                           Must match the name(s) of the data directories.
        data_dir (<str>): directory of the data folder containing sites folders. 
        models (list<str>): Comma-separated list of model names to train.
                            Options: ['rf', 'ann', 'lasso', 'xgb']
        predictors (list<str>): Comma-separated list of predictors. Ignored if
                                predictors_path is provided.
                                Certain keyword predictors are used to denote
                                specific sets of predictors:
                                ['temporal', 'all']
        predictors_paths (list<str>): Comma-separated list of paths to files
                                      containing predictor names. See
                                      predictors/metereological.txt for an
                                      example.
        inner_cv (int): Number of folds for k-fold cross validation in the
                        training set(s) for selecting model hyperparameters.
        n_iter (int): Number of parameter settings that are sampled in the
                      inner cross validation.
        log_metrics (list<str>): Validation metrics to log.
        overwrite_existing_models (bool): Whether to overwrite models if they
                                          already exist.
        seed (int): Base seed; fold i of a seed-aware model uses seed + i.
        model_kwargs (dict or JSON str): Extra constructor arguments for the
                                         sequence (FluxBERT) models only, e.g.
                                         '{"epochs": 3, "d_model": 32}'.

    Saves trained models to data/{SiteID}/{model}/{predictor}/
    for each {SiteID}, {model}, and {predictor} subset.
    """
    general_args = ['sites', 'models', 'predictors', 'predictors_paths',
                    'overwrite_existing_models', 'n_jobs']
    if isinstance(model_kwargs, str):
        model_kwargs = json.loads(model_kwargs)
    args = locals().copy()
    data_dir = Path(data_dir)
    if isinstance(sites, str):
        sites = sites.split(",")
    if isinstance(models, str):
        models = models.split(",")
        for model in models:
            try:
                get_model_class(model)
            except Exception as e:
                raise ValueError(f"Model {model} not supported.")
  
    predictor_subsets = parse_predictors(predictors_paths, predictors)

    for site in sites:
        # Ensure that preprocessing has been run on this site
        site_data_dir = data_dir / site
        train_dir = site_data_dir / "training"
        if not train_dir.exists() or len(list(train_dir.iterdir())) < 1:
            raise ValueError(f"You must run preprocessing on site {site}" +
                             "before training.")

        # Load the training and validation sets.
        # Read n_train from args.json (ground truth) rather than globbing, so
        # stale fold files from a prior run with larger n_train are ignored.
        site_args_path = site_data_dir / "args.json"
        if site_args_path.exists():
            with site_args_path.open() as f:
                n_train = json.load(f).get('n_train', 0)
        if not n_train:
            n_train = len(list(train_dir.glob("train*.csv")))
        train_sets = [
            pd.read_csv(train_dir / f"train{i+1}.csv")
            for i in range(n_train)
        ]
        valid_sets = [
            pd.read_csv(train_dir / f"valid{i+1}.csv")
            for i in range(n_train)
        ]

        save_dir = site_data_dir / "models"
        save_dir.mkdir(exist_ok=True)

        # Load site-specific gap-length PMF for FluxBERT pretraining masking.
        # Written by preprocess as gap_dist.npy; None triggers a geometric fallback.
        gap_dist_path = site_data_dir / "gap_dist.npy"
        sampling_pmf = np.load(gap_dist_path) if gap_dist_path.exists() else None

        for model in models:
            ModelClass = get_model_class(model)
            for predictor_subset_name, predictor_subset in predictor_subsets.items():
                # Check if predictor exists in the data
                for data_set in train_sets + valid_sets:
                    check_predictors_present(data_set, predictor_subset)

                model_dir = save_dir / model / predictor_subset_name
                model_dir.mkdir(exist_ok=True, parents=True)
                args_path = model_dir / "args.json"
                if (
                        len(list(model_dir.glob("*.pkl"))) > 0
                        and not overwrite_existing_models
                ):
                    with args_path.open() as f: ## TODO: double-check model matching detection
                        prev_args = json.load(f)
                    # If args don't match, raise a ValueError and ask that
                    # the user specifies overwrite_existing_models=True.
                    for key, value in args.items():
                        if key in general_args:
                            continue
                        if key not in prev_args:
                            continue  # new parameter added since model was saved
                        prev_value = prev_args.get(key)
                        if prev_value != value:
                            raise ValueError(
                                f"You supplied {key}={value} but the saved model" +
                                f" used {key}={prev_value}. Please specify "
                                "overwrite_existing_models=True to overwrite."
                            )
                else:
                    # Either model doesn't exist or
                    # overwrite_existing_models=True
                    # Write args to file
                    with args_path.open('w') as f:
                        json.dump(args, f)

                # Skip entirely if all folds and results are already on disk.
                scores_path = model_dir / "training_results.csv"
                all_folds_exist = all(
                    (model_dir / f"model{i+1}.pkl").exists()
                    for i in range(n_train)
                )
                if not overwrite_existing_models and all_folds_exist:
                    if not scores_path.exists():
                        # All pkl files present but csv missing (e.g. prior crash
                        # after folds finished). Recompute scores from saved models
                        # without retraining.
                        print(f"Model training...\n" +
                              f" - site: {site}\n" +
                              f" - model: {model}\n" +
                              f" - predictors: {predictor_subset_name}\n" +
                              f" - All folds on disk, rebuilding training_results.csv...\n")
                        scores = defaultdict(list)
                        for i, (_, valid_set) in enumerate(zip(train_sets, valid_sets)):
                            model_path = model_dir / f"model{i+1}.pkl"
                            with model_path.open("rb") as f:
                                model_obj = pkl.load(f)
                            for metric in log_metrics:
                                scores[metric].append(
                                    model_obj.evaluate(valid_set, valid_set['FCH4'], metric)
                                )
                        pd.DataFrame(scores).to_csv(scores_path, index=False)
                    print(f"Model training...\n" +
                          f" - site: {site}\n" +
                          f" - model: {model}\n" +
                          f" - predictors: {predictor_subset_name}\n" +
                          f" - Already complete, skipping.\n")
                    continue

                predictor_subset_print = list(predictor_subset)
                if 'all' in predictor_subset_print:
                    predictor_subset_print = add_all_predictors(
                        predictor_subset_print, train_sets[0].columns
                    )

                print(f"Model training...\n" +
                      f" - site: {site}\n" +
                      f" - model: {model}\n" +
                      f" - predictors: {','.join(predictor_subset_print)}")

                # Sequence models (FluxBERT/FluxGPT) must run folds sequentially:
                # parallel folds each claim GPU memory, multiplying VRAM usage
                # by n_folds with no throughput benefit (GPU already parallelises
                # internally).  CPU models keep the caller-specified n_jobs.
                is_gpu_model = getattr(ModelClass, 'is_gpu_sequence', False)
                fold_n_jobs = 1 if is_gpu_model else n_jobs
                # When outer folds run in parallel, inner search uses 1 job to
                # avoid CPU oversubscription (n_outer * n_inner >> n_cores).
                inner_n_jobs = 1 if fold_n_jobs != 1 else -1
                print(f' - Training {len(train_sets)} folds (n_jobs={fold_n_jobs})...')
                fold_results = Parallel(n_jobs=fold_n_jobs)(
                    delayed(_train_one_fold)(
                        i, train_set, valid_set, ModelClass, predictor_subset,
                        inner_cv, n_iter, log_metrics, model_dir,
                        overwrite_existing_models, inner_n_jobs,
                        sampling_pmf=sampling_pmf, seed=seed,
                        model_kwargs=model_kwargs
                    )
                    for i, (train_set, valid_set) in enumerate(zip(train_sets, valid_sets))
                )

                scores = defaultdict(list)
                for fold_scores in fold_results:
                    for metric, score in fold_scores.items():
                        scores[metric].append(score)

                scores_df = pd.DataFrame(scores)
                scores_df.to_csv(scores_path, index=False)

            print(f" - Done model training.\n")
