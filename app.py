# coding=utf-8
"""
Unitstrand -- unit-true formulas, evolved.
Streamlit app: unit-constrained GEP equation discovery, fully configurable in the browser.
Run with: streamlit run app.py  (or run_app.sh / run_app.bat).

Unit consistency is enforced two independent ways, both configurable in section 5:
unit-aware mutation (an on/off toggle, a bias strength, and a bias scope) steers the search
toward dimensionally consistent equations, and the unit-constraint schedule decides which
boosting rounds must be exactly dimensionally correct.

LAYOUT: follows the sidebar-setup / main-area-results convention of the 2M2P app -- all
configuration (dataset, response/feature variables, units, split, unit-constraint method, GEP
hyperparameters, run controls) lives in a numbered sequence of sections in the LEFT SIDEBAR;
the main area is reserved for results only. There is exactly ONE input dataset and ONE model,
so every section appears exactly once.

Sidebar sections:
  1. Dataset                  -- built-in synthetic beam example or upload your own file.
  2. Response & Feature Vars  -- which column is the target, which columns are inputs.
  3. Units & Split            -- per-column units (free-text, validated live), per-input-column
                                  scaling method (mean-ratio / min-max / log), target unit,
                                  train/val/test split, and the single seed (used for both the
                                  split and the GEP run below -- the only seed field in the app).
  4. Build Dataset            -- action step; builds the scaled train/val/test bundle.
  5. Unit-Constraint Method   -- unit-aware mutation on/off toggle + bias strength + bias
     (expander)                  scope (local sibling vs. whole-gene back-propagation), which
                                  rounds require exact dimensional correctness, and the unit
                                  penalty's scoring granularity (whole chromosome vs. per-gene).
  6. GEP Hyperparameters      -- rounds, population size, generations, partitioned populations,
     (expander)                  round-winner selection metric (MAE/R2), plus a nested Advanced
                                  sub-expander for gene shape (split into Round 1 vs. Rounds 2+,
                                  plus number of genes), round behavior (add a new term each
                                  round vs. fine-tune the last term in place), and operator
                                  probabilities (each labeled with what kind of mutation/
                                  crossover it performs), laid out two-per-row to save sidebar
                                  width.
  7. Run                      -- launches the pipeline in a background thread, live log +
                                  progress, Run/Reset buttons.

Main area: dataset status while unconfigured/unrun, then (once a run completes) a summary
table, downloadable equation report, and per-seed equations + true-vs-predicted plots.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gep_core.data_prep import build_data_bundle, load_dataframe
from gep_core.pipeline import PipelineConfig, RunState, run_all_seeds
from gep_core.units import parse_unit_string

APP_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = APP_DIR / 'examples'
BEAM_XLSX = EXAMPLES_DIR / 'synthetic_beam_shear_SI.xlsx'
BEAM_PRESET = EXAMPLES_DIR / 'beam_preset.json'
ASSETS_DIR = APP_DIR / 'assets'
LOGO_ICON = ASSETS_DIR / 'logo_icon_final.png'

st.set_page_config(page_title='Unitstrand', page_icon=str(LOGO_ICON), layout='wide')


# =====================================================================================
# Session-state defaults
# =====================================================================================
def _init_state():
    defaults = {
        'raw_df': None,
        'data_source': None,          # 'beam' or 'upload'
        'input_cols': [],
        'target_col': None,
        'units_by_col': {},
        'scaling_by_col': {},
        'target_unit': '1',
        'bundle': None,
        'bundle_summary': None,
        'run_state': None,
        'run_thread': None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# =====================================================================================
# Small layout helper -- ported from the 2M2P app's sidebar convention: render a list of
# zero-arg widget callables two per row (side by side in half-width columns) instead of one
# per full-width line. Sidebars are narrow, so this halves the vertical space a flat block of
# short numeric/slider widgets takes up. An odd number of renderers just leaves the last row
# with a single (full-width-feeling, since its column neighbor is empty) widget.
# =====================================================================================
def _paired_widgets(renderers):
    for i in range(0, len(renderers), 2):
        pair = renderers[i:i + 2]
        cols = st.columns(2)
        for col, render in zip(cols, pair):
            with col:
                render()


# =====================================================================================
# Sidebar section 1: Dataset
# =====================================================================================
def _render_dataset_section():
    st.subheader('1. Dataset')
    source = st.radio('Dataset source', ['Built-in synthetic beam example', 'Upload your own dataset'],
                       horizontal=True, label_visibility='collapsed')

    if source == 'Built-in synthetic beam example':
        if st.session_state['data_source'] != 'beam':
            preset = json.loads(BEAM_PRESET.read_text())
            df = load_dataframe(str(BEAM_XLSX))
            df = df.rename(columns=preset.get('column_rename', {}))
            st.session_state['raw_df'] = df
            st.session_state['data_source'] = 'beam'
            st.session_state['input_cols'] = preset['input_columns']
            st.session_state['target_col'] = preset['target_column']
            st.session_state['units_by_col'] = dict(preset['units_by_column'])
            st.session_state['target_unit'] = preset['target_unit']
        st.caption('Using the bundled synthetic RC-beam shear dataset '
                   '(`synthetic_beam_shear_SI.xlsx`, SI units, generated by '
                   '`make_synthetic_beams.py`), with columns/units pre-filled below -- edit '
                   'anything if you like.')
    else:
        uploaded = st.file_uploader('Upload a CSV or Excel file', type=['csv', 'xlsx', 'xls'])
        if uploaded is not None:
            try:
                df = load_dataframe(uploaded, filename=uploaded.name)
            except Exception as e:
                st.error(f'Could not read file: {e}')
                df = None
            if df is not None and st.session_state['data_source'] != f'upload:{uploaded.name}':
                st.session_state['raw_df'] = df
                st.session_state['data_source'] = f'upload:{uploaded.name}'
                numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
                st.session_state['input_cols'] = numeric_cols[:-1] if len(numeric_cols) > 1 else numeric_cols
                st.session_state['target_col'] = numeric_cols[-1] if numeric_cols else None
                st.session_state['units_by_col'] = {c: '1' for c in st.session_state['input_cols']}
                st.session_state['target_unit'] = '1'

    df = st.session_state['raw_df']
    if df is None:
        st.caption('Choose the built-in example or upload a dataset to continue.')
    else:
        st.caption(f'Preview -- {len(df)} rows x {len(df.columns)} columns')
        st.dataframe(df.head(10), use_container_width=True, height=180)
    return df


# =====================================================================================
# Sidebar section 2: Response & Feature Variables
# =====================================================================================
def _render_response_features_section(df):
    st.subheader('2. Response & Feature Variables')
    if df is None:
        st.caption('Load a dataset above first.')
        return [], None

    all_cols = df.columns.tolist()
    c1, c2 = st.columns([1, 2])
    with c1:
        target_options = all_cols
        default_target = st.session_state['target_col'] if st.session_state['target_col'] in target_options else target_options[0]
        target_col = st.selectbox('Response variable', target_options,
                                   index=target_options.index(default_target), key='cfg_target_col')
    with c2:
        feature_candidates = [c for c in all_cols if c != target_col]
        default_features = [c for c in st.session_state['input_cols'] if c in feature_candidates]
        input_cols = st.multiselect('Feature variables', feature_candidates,
                                     default=default_features, key='cfg_input_cols')

    st.session_state['target_col'] = target_col
    st.session_state['input_cols'] = input_cols
    return input_cols, target_col


# =====================================================================================
# Sidebar section 3: Units & Split
# =====================================================================================
_SCALING_LABEL_TO_METHOD = {
    'Mean-ratio (default)': 'mean_ratio',
    'Min-max [0,1]': 'min_max',
    'Log': 'log',
    'None (raw units)': 'none',
}
_SCALING_METHOD_TO_LABEL = {v: k for k, v in _SCALING_LABEL_TO_METHOD.items()}


def _render_units_and_split_section(df, input_cols, target_col):
    units_by_col, scaling_by_col, train_pct, val_pct, test_pct, split_seed = {}, {}, 60, 20, 20, 0
    with st.expander('3. Units & Split', expanded=False):
        if df is None:
            st.caption('Load a dataset above first.')
            return units_by_col, scaling_by_col, train_pct, val_pct, test_pct, split_seed

        st.caption('Unit strings are free-text (e.g. `m`, `N/m^2`, `kg*m/s^2`, or `1` for '
                   'dimensionless) -- validated live as you type. Scaling applies only to '
                   'inputs (never the response) -- "Mean-ratio" divides by the train-set mean '
                   '(falling back to std, then 1.0); "Min-max" maps the train-set range to '
                   '[0,1]; "Log" takes the natural log and requires strictly positive values; '
                   '"None (raw units)" leaves the column unscaled (matches the 2M2P tool\'s '
                   'default). Choosing Log forces that column\'s unit to `1` (dimensionless) '
                   'below, since ln(x) is not dimensionally meaningful in the unit checker.')
        if input_cols:
            bulk_col1, bulk_col2 = st.columns([3, 1])
            with bulk_col1:
                bulk_scaling_label = st.selectbox(
                    'Scaling method for all input columns', options=list(_SCALING_LABEL_TO_METHOD.keys()),
                    key='cfg_bulk_scaling_label',
                    help='Sets every input column below to this scaling method in one click '
                         '(never the response/target -- that is always mean-ratio-scaled, see '
                         'module note). You can still override individual columns afterward in '
                         'the table.')
            with bulk_col2:
                st.write('')  # vertical spacer to align the button with the selectbox
                st.write('')
                if st.button('Apply to all', key='btn_apply_scaling_all', use_container_width=True):
                    bulk_method = _SCALING_LABEL_TO_METHOD[bulk_scaling_label]
                    for c in input_cols:
                        st.session_state['scaling_by_col'][c] = bulk_method
                    st.session_state.pop('unit_editor', None)
                    st.rerun()

            unit_rows = pd.DataFrame({
                'column': input_cols,
                'unit': [st.session_state['units_by_col'].get(c, '1') for c in input_cols],
                'scaling': [_SCALING_METHOD_TO_LABEL.get(
                    st.session_state['scaling_by_col'].get(c, 'mean_ratio'), 'Mean-ratio (default)')
                    for c in input_cols],
            })
            edited = st.data_editor(
                unit_rows, hide_index=True, use_container_width=True, key='unit_editor', num_rows='fixed',
                column_config={
                    'scaling': st.column_config.SelectboxColumn(
                        'scaling', options=list(_SCALING_LABEL_TO_METHOD.keys()), required=True),
                })
            problems = []
            log_cols = []
            for _, row in edited.iterrows():
                col, unit_str = row['column'], str(row['unit'])
                method = _SCALING_LABEL_TO_METHOD.get(row['scaling'], 'mean_ratio')
                scaling_by_col[col] = method
                if method == 'log':
                    log_cols.append(col)
                try:
                    parse_unit_string(unit_str)
                    units_by_col[col] = unit_str
                except Exception as e:
                    problems.append(f'{col}: {e}')
                    units_by_col[col] = unit_str
            if problems:
                st.error('Invalid unit string(s):\n' + '\n'.join(problems))
            if log_cols:
                st.caption(f"Log scaling selected for: {', '.join(log_cols)} -- their unit will "
                           f"be treated as `1` (dimensionless) regardless of what's entered above.")
        st.session_state['units_by_col'] = units_by_col
        st.session_state['scaling_by_col'] = scaling_by_col

        target_unit = st.text_input('Response unit', value=st.session_state['target_unit'],
                                     key='cfg_target_unit')
        try:
            parse_unit_string(target_unit)
            st.session_state['target_unit'] = target_unit
        except Exception as e:
            st.error(f'Invalid response unit: {e}')

        st.markdown('**Train / validation / test split**')
        train_pct = st.slider('Train %', 10, 90, 60, key='cfg_train_pct')
        val_pct = st.slider('Validation %', 5, 60, 20, key='cfg_val_pct')
        test_pct = max(100 - train_pct - val_pct, 5)
        st.caption(f'Test % = {test_pct} (remainder)')

        st.markdown('**Seed**')
        split_seed = st.number_input(
            'Seed', value=0, step=1, key='cfg_seed',
            help='The one seed used in this app -- controls both the train/val/test split above '
                 'and the GEP run in section 6/7. A multi-seed robustness-analysis mode (running '
                 'several seeds back to back) may come back as a separate, explicit option later.')

    return units_by_col, scaling_by_col, train_pct, val_pct, test_pct, split_seed


# =====================================================================================
# Sidebar section 4: Build Dataset (action step)
# =====================================================================================
def _render_build_dataset_section(df, input_cols, target_col, units_by_col, scaling_by_col,
                                   train_pct, val_pct, test_pct, split_seed):
    st.subheader('4. Build Dataset')
    if df is None or not input_cols or target_col is None:
        st.caption('Finish sections 1-3 first.')
        return

    if st.button('Build dataset', type='primary', use_container_width=True):
        try:
            bundle = build_data_bundle(
                df=df, input_cols=input_cols, target_col=target_col,
                units_by_col=units_by_col, target_unit=st.session_state['target_unit'],
                train_frac=train_pct / 100.0, val_frac=val_pct / 100.0, test_frac=test_pct / 100.0,
                split_seed=int(split_seed), scaling_by_col=scaling_by_col,
            )
            st.session_state['bundle'] = bundle
            st.session_state['bundle_summary'] = {
                'n_train': len(bundle.Y_train_real), 'n_val': len(bundle.Y_val_real),
                'n_test': len(bundle.Y_test_real), 'variable_names': bundle.variable_names,
            }
            st.success(f"Built: {len(bundle.Y_train_real)} train / {len(bundle.Y_val_real)} val / "
                       f"{len(bundle.Y_test_real)} test rows.")
        except Exception as e:
            st.error(f'Failed to build dataset: {e}')

    if st.session_state['bundle'] is not None:
        st.caption('A dataset is loaded and ready -- configure sections 5-7 below, then Run.')


# =====================================================================================
# Sidebar section 5: Unit-Constraint Method
# =====================================================================================
def _render_unit_constraint_section(bundle):
    with st.expander('5. Unit-Constraint Method', expanded=False):
        if bundle is None:
            st.caption('Build a dataset above first.')
            return

        st.markdown('**Unit-aware mutation**')
        unit_aware_mutation_enabled = st.toggle(
            'Enable unit-aware mutation', value=True, key='cfg_unit_aware_mutation_enabled',
            help='When ON, point-mutation terminal replacement is biased toward unit-matching '
                 'terminals instead of a plain uniform draw (where it applies depends on "What '
                 'the bias targets" below). When '
                 'OFF, terminal replacement is always a plain uniform draw (equivalent to '
                 'setting the bias strength below to 0).')
        if unit_aware_mutation_enabled:
            st.caption('Biases point-mutation terminal replacement toward unit-matching '
                       'terminals, instead of a plain uniform draw.')
            unit_bias_strength = st.slider('Unit bias strength', 0.0, 10.0, 3.0, key='cfg_unit_bias_strength',
                                            help='weight = exp(-strength * unit_distance); 0 reduces to plain uniform.')
            scope_label = st.radio(
                'What the bias targets',
                ['Sibling (local, default)', 'Whole gene (back-propagated)'],
                key='cfg_unit_mutation_scope_label',
                help='"Sibling" only fires when the mutated slot\'s immediate parent is +/- , '
                     'and biases toward whatever unit the OTHER side of that same +/- '
                     'currently happens to have -- a cheap, local, one-hop heuristic that '
                     'ignores × and ÷ parents entirely. "Whole gene" instead works '
                     'out, from the gene\'s root all the way down to this exact slot, what '
                     'unit would actually need to sit here for the WHOLE GENE to come out '
                     'dimensionally correct -- not just to match one neighboring term, '
                     'but inserting a feature that moves the gene it\'s part of toward the '
                     'correct overall unit. Covers every operator (+, -, ×, ÷, '
                     '√) along the path, not just +/-, and for multiplication-linked '
                     'chromosomes also accounts for what the OTHER genes currently resolve '
                     'to. More expensive to compute per mutation than "Sibling", but gives a '
                     'much sharper, gene-wide directional signal.')
            unit_mutation_scope = 'whole_gene' if scope_label.startswith('Whole gene') else 'sibling'
        else:
            st.caption('Unit-aware mutation is disabled -- terminal replacement uses a plain uniform draw.')
            unit_bias_strength = 0.0
            unit_mutation_scope = 'sibling'

        st.markdown('**Unit-constraint schedule**')
        st.caption('Which boosting rounds require an individual to be EXACTLY dimensionally correct '
                   'to be eligible at all.')
        mode_label = st.radio('Rounds requiring exact units',
                               ['Only round 1 (default)', 'All rounds', 'None (unconstrained baseline)', 'Custom'],
                               key='cfg_unit_constraint_mode_label')
        mode_map = {'Only round 1 (default)': 'first_round', 'All rounds': 'all_rounds',
                    'None (unconstrained baseline)': 'none', 'Custom': 'custom'}
        unit_constraint_mode = mode_map[mode_label]
        unit_constraint_custom_rounds = []
        if unit_constraint_mode == 'custom':
            rounds_str = st.text_input('Custom round numbers requiring exact units (comma-separated)',
                                        '1', key='cfg_unit_constraint_custom_rounds_str')
            unit_constraint_custom_rounds = [int(x) for x in rounds_str.split(',') if x.strip()]

        unit_tol = st.number_input('Unit tolerance (max |unit_penalty - 1.0| to count as exact)',
                                    value=1e-6, format='%.2e', key='cfg_unit_tol')

        st.markdown('**Unit-penalty granularity**')
        granularity_label = st.radio(
            'How the unit penalty is scored',
            ['Whole chromosome (default)', 'Per gene (mean across genes)'],
            key='cfg_unit_penalty_granularity_label',
            help='"Whole chromosome" simplifies ALL genes (already combined via the gene '
                 'linking operator -- section 6 Advanced) into ONE expression and checks only '
                 'that single derived unit against the response unit. For a multigenic, '
                 'addition-linked chromosome this means every gene only gets compared to '
                 'whichever gene happens to come first, not directly to the response unit -- '
                 'two different failure modes get blended into one number. "Per gene" instead '
                 'checks each gene\'s own unit against the response unit independently, then '
                 'averages across genes -- a more granular signal ("3 of 4 genes are already '
                 'right, only this one is off") that may give evolution a clearer gradient to '
                 'follow. Only meaningful when the gene linking operator (section 6 Advanced) '
                 'is set to Addition and Number of genes > 1 -- with Multiplication linking, '
                 'genes are supposed to have different units that only need to multiply out '
                 'correctly, so this setting is automatically ignored (falls back to "Whole '
                 'chromosome") in that case.')
        unit_penalty_granularity = 'per_gene' if granularity_label.startswith('Per gene') else 'whole_chromosome'

        st.session_state['unit_config'] = dict(
            unit_aware_mutation_enabled=unit_aware_mutation_enabled,
            unit_bias_strength=unit_bias_strength,
            unit_mutation_scope=unit_mutation_scope,
            unit_constraint_mode=unit_constraint_mode, unit_constraint_custom_rounds=unit_constraint_custom_rounds,
            unit_tol=float(unit_tol),
            unit_penalty_granularity=unit_penalty_granularity,
        )


# =====================================================================================
# Sidebar section 6: GEP Hyperparameters
# =====================================================================================
def _render_hyperparameters_section(bundle):
    with st.expander('6. GEP Hyperparameters', expanded=False):
        if bundle is None:
            st.caption('Build a dataset above first.')
            return

        st.caption(f"Using seed {st.session_state.get('cfg_seed', 0)} (set once, in section 3 -- "
                   "Units & Split) for this run.")
        seeds = [int(st.session_state.get('cfg_seed', 0))]

        st.markdown('**Core**')
        _paired_widgets([
            lambda: st.number_input('Max boosting rounds', min_value=1, max_value=30, value=1,
                                     key='cfg_n_rounds',
                                     help='1 (default) runs a single round -- directly comparable to '
                                          '2M2P\'s Source model, which is also a single-shot search (no '
                                          'residual-boosting rounds on top). Raise this for multi-round '
                                          'residual boosting (see "Round behavior" below for what later '
                                          'rounds actually do).'),
            lambda: st.number_input('Population size', min_value=10, max_value=5000, value=500, step=10,
                                     key='cfg_pop_size'),
            lambda: st.number_input('Generations per sub-population', min_value=5, max_value=2000, value=200,
                                     step=5, key='cfg_max_gen'),
            lambda: st.number_input('Partitioned populations (per round)', min_value=1, max_value=60, value=50,
                                     key='cfg_n_subpops',
                                     help='The per-round population budget is split into this many '
                                          'independently-evolved partitions; their final hall-of-fame + '
                                          'population are pooled afterward and the single best candidate '
                                          'is picked. 50 matches 2M2P\'s default restart count -- with max '
                                          'boosting rounds now defaulting to 1, a default run\'s total '
                                          'search effort is directly comparable to 2M2P\'s single-shot '
                                          '50-restart Source model.'),
            lambda: st.number_input('Min combined R2 improvement to keep a term', value=0.002, format='%.4f',
                                     key='cfg_min_r2_improvement',
                                     help='A round\'s winning candidate is only accepted into the ensemble '
                                          'if it improves this equal-weighted train+val R2 '
                                          '(0.5*(train_r2 + val_r2)) by more than this amount -- same '
                                          'combined-split philosophy as the round-winner selection metric '
                                          'above, rather than gating on validation R2 alone.'),
        ])
        round_selection_label = st.radio(
            'Round-winner selection metric', ['MAE (default, recommended)', 'R2 (matches 2M2P)'],
            key='cfg_round_selection_metric_label',
            help='How the best candidate is picked within a round (and whether a round\'s best '
                 'candidate clears the bar to be accepted into the ensemble). MAE is this tool\'s '
                 'original, deliberately anti-overfitting choice (equal-weighted train+val MAE, '
                 'which avoids letting a much-larger validation split dominate the score). R2 '
                 'matches 2M2P\'s Source-model selection, which scores candidates by R2 instead.')
        round_selection_metric = 'r2' if round_selection_label.startswith('R2') else 'mae'

        with st.expander('Advanced: gene shape & operator probabilities', expanded=False):
            st.markdown('**Gene / chromosome shape**')

            st.caption('Round 1 explores a fresh, longer expression from scratch; every later '
                       'boosting round only needs to fit a smaller residual term, so it typically '
                       'uses a shorter head.')
            st.markdown('_Round 1_')
            _paired_widgets([
                lambda: st.number_input('Head length', min_value=1, max_value=50, value=17,
                                         key='cfg_round1_head_length',
                                         help='Head length used only for round 1.'),
            ])
            st.markdown('_Rounds 2+_')
            _paired_widgets([
                lambda: st.number_input('Head length', min_value=1, max_value=50, value=5,
                                         key='cfg_head_length',
                                         help='Head length used for every boosting round after round 1 '
                                              'in "Add a new term" mode. Ignored in "Fine-tune" mode, '
                                              'which reuses round 1\'s head length instead (see Round '
                                              'behavior below) to keep the refined term\'s structure '
                                              'compatible with the term it started from.'),
            ])
            round_mode_label = st.radio(
                'Round behavior (rounds 2+)',
                ['Add a new term each round (default)', 'Fine-tune the last term each round'],
                key='cfg_round_mode_label',
                help='Round 1 is unaffected either way -- it always searches for a fresh first term. '
                     '"Add a new term" is this tool\'s original residual-boosting behavior: every later '
                     'round hunts for an ADDITIONAL term appended to the ensemble. "Fine-tune the last '
                     'term" instead REFINES the most recently accepted term in place (seeding each '
                     'partitioned population with a copy of it rather than starting fully random, and '
                     'replacing it on acceptance instead of appending). Useful for e.g. running round 1 '
                     'under a strict unit constraint (section 5) to find a dimensionally-valid '
                     'expression, then relaxing that constraint for later rounds while keeping '
                     'unit-aware mutation\'s soft bias -- letting the same expression keep improving '
                     'without being forced to stay exactly dimensionally correct.')
            round_mode = 'fine_tune_last' if round_mode_label.startswith('Fine-tune') else 'add_terms'
            st.markdown('_All rounds_')
            _paired_widgets([
                lambda: st.number_input('Number of genes', min_value=1, max_value=10, value=4,
                                         key='cfg_n_genes',
                                         help='Genes per chromosome, applied to EVERY round. 1 = a '
                                              'single-gene (monogenic) expression. >1 builds a '
                                              'multigenic chromosome whose genes are combined by the '
                                              '"Gene linking operator" below -- raised from this tool\'s '
                                              'old default of 1 to match 2M2P\'s default of 4, giving '
                                              'each round the same joint multi-term expressive power at '
                                              'no extra runtime cost.'),
                lambda: st.number_input('RNC array length', min_value=1, max_value=50, value=10,
                                         key='cfg_rnc_array_length'),
                lambda: st.number_input('RNC min', value=-10, key='cfg_rnc_min'),
                lambda: st.number_input('RNC max', value=10, key='cfg_rnc_max'),
                lambda: st.number_input('Tournament size', min_value=2, max_value=50, value=5,
                                         key='cfg_tournament_size'),
                lambda: st.number_input('Elites per sub-population', min_value=0, max_value=20, value=1,
                                         key='cfg_n_elites'),
            ])
            gene_linker_label = st.radio(
                'Gene linking operator (only matters when Number of genes > 1)',
                ['Addition (sum of genes, default)', 'Multiplication (product of genes)'],
                key='cfg_gene_linker_label',
                help='How a multigenic chromosome\'s genes are combined into one scalar output. '
                     '"Addition" is this tool\'s original behavior: every gene is a separate additive '
                     'term, so all genes must independently resolve to the SAME unit for the '
                     'chromosome to be dimensionally valid (e.g. 2M2P-style joint additive models). '
                     '"Multiplication" instead multiplies the genes together, so a single chromosome '
                     'can express something like (a length-valued gene) times (an area-valued gene) '
                     'to reach a volume-valued output -- units combine across genes instead of having '
                     'to match, and the dimensional-analysis checker already handles this correctly '
                     'either way.')
            gene_linker = 'product' if gene_linker_label.startswith('Multiplication') else 'sum'

            st.markdown('**Operator probabilities**')
            st.caption('Each generation, every operator below fires independently with its own '
                       'probability on the individuals selected for the next generation.')
            _paired_widgets([
                lambda: st.slider('Point mutation (replace a node with a random one)', 0.0, 1.0, 0.05,
                                   key='cfg_mut_uniform_ind_pb',
                                   help='Per-locus probability of swapping a function or terminal for a '
                                        'new random one. Terminal replacements are also unit-biased '
                                        'when unit-aware mutation is on (see section 5).'),
                lambda: st.slider('Inversion (reverse a head segment)', 0.0, 1.0, 0.1,
                                   key='cfg_mut_invert_pb',
                                   help='Probability of reversing the order of a short randomly-chosen '
                                        'segment within a gene\'s head.'),
                lambda: st.slider('IS transposition (copy a segment into the head)', 0.0, 1.0, 0.1,
                                   key='cfg_mut_is_transpose_pb',
                                   help='Probability of copying a short segment from elsewhere in the '
                                        'gene and inserting it into the head, shifting the rest along.'),
                lambda: st.slider('RIS transposition (copy a segment to the gene root)', 0.0, 1.0, 0.1,
                                   key='cfg_mut_ris_transpose_pb',
                                   help='Like IS transposition, but the copied segment always starts '
                                        'with a function and is inserted at the very start of the gene.'),
                lambda: st.slider('Gene transposition (reorder genes)', 0.0, 1.0, 0.1,
                                   key='cfg_mut_gene_transpose_pb',
                                   help='Only has an effect when "Number of genes" above is > 1: moves a '
                                        'randomly-chosen gene to the front of the chromosome.'),
                lambda: st.slider('One-point crossover (recombine at 1 cut point)', 0.0, 1.0, 0.3,
                                   key='cfg_cx_1p_pb',
                                   help='Probability that two selected parents swap material after a '
                                        'single random cut point in the chromosome.'),
                lambda: st.slider('Two-point crossover (recombine at 2 cut points)', 0.0, 1.0, 0.2,
                                   key='cfg_cx_2p_pb',
                                   help='Probability that two selected parents swap the material '
                                        'between two random cut points in the chromosome.'),
                lambda: st.slider('Gene crossover (swap whole genes)', 0.0, 1.0, 0.1,
                                   key='cfg_cx_gene_pb',
                                   help='Only has an effect when "Number of genes" above is > 1: swaps '
                                        'one or more whole genes between two parents.'),
            ])

        st.session_state['gep_config'] = dict(
            seeds=seeds, n_rounds=int(st.session_state['cfg_n_rounds']),
            pop_size=int(st.session_state['cfg_pop_size']), max_gen=int(st.session_state['cfg_max_gen']),
            n_subpops=int(st.session_state['cfg_n_subpops']),
            min_r2_improvement=float(st.session_state['cfg_min_r2_improvement']),
            round_selection_metric=round_selection_metric,
            round_mode=round_mode,
            head_length=int(st.session_state['cfg_head_length']),
            round1_head_length=int(st.session_state['cfg_round1_head_length']),
            n_genes=int(st.session_state['cfg_n_genes']),
            gene_linker=gene_linker,
            rnc_array_length=int(st.session_state['cfg_rnc_array_length']),
            rnc_min=int(st.session_state['cfg_rnc_min']), rnc_max=int(st.session_state['cfg_rnc_max']),
            tournament_size=int(st.session_state['cfg_tournament_size']),
            n_elites=int(st.session_state['cfg_n_elites']),
            mut_uniform_ind_pb=st.session_state['cfg_mut_uniform_ind_pb'],
            mut_invert_pb=st.session_state['cfg_mut_invert_pb'],
            mut_is_transpose_pb=st.session_state['cfg_mut_is_transpose_pb'],
            mut_ris_transpose_pb=st.session_state['cfg_mut_ris_transpose_pb'],
            mut_gene_transpose_pb=st.session_state['cfg_mut_gene_transpose_pb'],
            cx_1p_pb=st.session_state['cfg_cx_1p_pb'], cx_2p_pb=st.session_state['cfg_cx_2p_pb'],
            cx_gene_pb=st.session_state['cfg_cx_gene_pb'],
        )


# =====================================================================================
# Sidebar section 7: Run
# =====================================================================================
def _build_full_config() -> PipelineConfig:
    kwargs = {}
    kwargs.update(st.session_state.get('gep_config', {}))
    kwargs.update(st.session_state.get('unit_config', {}))
    return PipelineConfig(**kwargs)


def _render_run_section(bundle):
    st.subheader('7. Run')
    if bundle is None:
        st.caption('Build a dataset above first.')
        return

    col_run, col_reset = st.columns(2)
    run_disabled = st.session_state['run_state'] is not None and not st.session_state['run_state'].done
    with col_run:
        if st.button('Run GEP', type='primary', disabled=run_disabled, use_container_width=True):
            config = _build_full_config()
            rs = RunState()
            st.session_state['run_state'] = rs
            thread = threading.Thread(target=run_all_seeds, args=(config, bundle, rs), daemon=True)
            st.session_state['run_thread'] = thread
            thread.start()
            st.rerun()
    with col_reset:
        if st.button('Reset / new run', use_container_width=True):
            st.session_state['run_state'] = None
            st.session_state['run_thread'] = None
            st.rerun()

    rs = st.session_state['run_state']
    if rs is None:
        st.caption('Configure sections 5-6 above, then click "Run GEP".')
        return

    progress = rs.get_progress()
    logs = rs.get_logs()
    if progress:
        seed_index = progress.get('seed_index', 0)
        n_seeds = progress.get('n_seeds', 1)
        round_num = progress.get('round', 0)
        n_rounds = progress.get('n_rounds', 1)
        frac = (seed_index + (round_num / max(n_rounds, 1))) / max(n_seeds, 1)
        st.progress(min(max(frac, 0.0), 1.0))
        st.caption(f"seed {progress.get('seed')} ({seed_index+1}/{n_seeds})  "
                   f"round {round_num}/{n_rounds}  "
                   f"sub-pop {progress.get('sub_idx', '-')}/{progress.get('n_subpops', '-')}")

    with st.expander('Live log', expanded=not rs.done):
        st.code('\n'.join(logs[-400:]) or '(no output yet)', language=None)

    if not rs.done:
        time.sleep(1.5)
        st.rerun()


# =====================================================================================
# Main-area: Results
# =====================================================================================
def _plot_true_vs_pred(y_true, y_pred, title):
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode='markers', name='samples',
                              marker=dict(size=7, opacity=0.7, color='#1f77b4')))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', name='y = x',
                              line=dict(dash='dash', color='gray')))
    fig.update_layout(title=title, xaxis_title='True', yaxis_title='Predicted',
                       height=420, margin=dict(t=40, b=20),
                       template='plotly_white', plot_bgcolor='white', paper_bgcolor='white',
                       font=dict(color='black'))
    fig.update_xaxes(gridcolor='#e5e5e5', zerolinecolor='#d0d0d0', linecolor='#d0d0d0')
    fig.update_yaxes(gridcolor='#e5e5e5', zerolinecolor='#d0d0d0', linecolor='#d0d0d0')
    return fig


def _render_results_main_area():
    title_col1, title_col2 = st.columns([1, 11], vertical_alignment='center')
    with title_col1:
        if LOGO_ICON.exists():
            st.image(str(LOGO_ICON), width=60)
    with title_col2:
        st.title('Unitstrand')
    st.caption('Unit-true formulas, evolved -- discover unit-consistent symbolic equations from your '
               'own data, with full control over how dimensional-analysis constraints are enforced.')

    bundle = st.session_state['bundle']
    if bundle is None:
        st.info('Configure the dataset in the sidebar (sections 1-4) to begin.')
        return

    rs = st.session_state['run_state']
    if rs is None:
        summ = st.session_state['bundle_summary']
        st.success(f"Dataset ready: {summ['n_train']} train / {summ['n_val']} val / "
                   f"{summ['n_test']} test rows. Variables: {', '.join(summ['variable_names'])} "
                   f"-> target `{bundle.target_col}`.")
        st.info('Configure the unit-constraint method and GEP hyperparameters in the sidebar '
                '(sections 5-6), then click "Run GEP" in section 7.')
        return

    if not rs.done:
        st.info('Run in progress -- see live progress and logs in the sidebar.')
        return

    if rs.error:
        st.error(f'Run failed: {rs.error}')
        return

    result = rs.result
    per_seed = result['per_seed']

    st.subheader('Results')
    st.subheader('Summary across seeds')
    summary_df = pd.DataFrame([{
        'seed': r['seed'], '#terms': len(r['ensemble']),
        'train R2': r['train_r2'], 'val R2': r['val_r2'], 'test R2': r['test_r2'],
        'test MAE': r['test_mae'], 'test RMSE': r['test_rmse'], 'elapsed (s)': r['elapsed_s'],
    } for r in per_seed])
    st.dataframe(summary_df, use_container_width=True)
    st.download_button('Download summary CSV', summary_df.to_csv(index=False),
                        file_name='gep_summary.csv', mime='text/csv')

    report_lines = []
    for r in per_seed:
        report_lines.append(f"seed {r['seed']}: train R2={r['train_r2']:.4f} "
                             f"val R2={r['val_r2']:.4f} test R2={r['test_r2']:.4f}")
        for term in r['ensemble']:
            report_lines.append(f"  round {term['round']}: {term['coeff']:.6g} * "
                                 f"({term['expr_expanded']})   units={term['units']}  "
                                 f"unit_penalty={term['penalty']}")
    report_text = '\n'.join(report_lines)
    st.download_button('Download full equation report (.txt)', report_text,
                        file_name='gep_equations.txt', mime='text/plain')

    st.subheader('Per-seed equations and true-vs-predicted plots')
    seed_tabs = st.tabs([f'seed {r["seed"]}' for r in per_seed])
    for seed_tab, r in zip(seed_tabs, per_seed):
        with seed_tab:
            st.markdown('**Ensemble (scaled-variable form, expanded to raw variables):**')
            for term in r['ensemble']:
                st.markdown(f"- round {term['round']}: `{term['coeff']:.6g} * "
                            f"({term['expr_expanded']})`  &nbsp; units=`{term['units']}`  "
                            f"unit_penalty=`{term['penalty']:.4g}`")
            if not r['ensemble']:
                st.markdown('_(no terms accepted)_')

            pcol1, pcol2, pcol3 = st.columns(3)
            with pcol1:
                st.plotly_chart(_plot_true_vs_pred(bundle.Y_train_real, r['pred_train'],
                                                    f"Train (R2={r['train_r2']:.3f})"),
                                 use_container_width=True, theme=None)
            with pcol2:
                st.plotly_chart(_plot_true_vs_pred(bundle.Y_val_real, r['pred_val'],
                                                    f"Validation (R2={r['val_r2']:.3f})"),
                                 use_container_width=True, theme=None)
            with pcol3:
                st.plotly_chart(_plot_true_vs_pred(bundle.Y_test_real, r['pred_test'],
                                                    f"Test (R2={r['test_r2']:.3f})"),
                                 use_container_width=True, theme=None)


# =====================================================================================
# Sidebar: render all setup sections in order
# =====================================================================================
with st.sidebar:
    st.title('Unitstrand Setup')
    _df = _render_dataset_section()
    _input_cols, _target_col = _render_response_features_section(_df)
    _units_by_col, _scaling_by_col, _train_pct, _val_pct, _test_pct, _split_seed = _render_units_and_split_section(
        _df, _input_cols, _target_col)
    _render_build_dataset_section(_df, _input_cols, _target_col, _units_by_col, _scaling_by_col,
                                   _train_pct, _val_pct, _test_pct, _split_seed)
    _render_unit_constraint_section(st.session_state['bundle'])
    _render_hyperparameters_section(st.session_state['bundle'])
    _render_run_section(st.session_state['bundle'])


# =====================================================================================
# Main area: results only
# =====================================================================================
_render_results_main_area()
