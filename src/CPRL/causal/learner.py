# Datei: src/CPRL/causal/learner.py

import numpy as np
import pandas as pd
from causallearn.search.ScoreBased.ExactSearch import bic_exact_search


class CausalModel:
    #class to save causal model for one action with DAG - Direct Acyclic Graph and CPTs - conditional propability table

    def __init__(self, action_name, dag_matrix, cpts, variable_names):
        self.action_name = action_name
        self.dag = dag_matrix   # (numpy array)
        self.cpts = cpts        # Conditional Probability Tables
        self.variables = variable_names

    def predict_reward_prob(self, state_dict):
        # gives the propapility for a positive reward (l_t, wp_t, nw_t).

        if 'reward' not in self.cpts: # if model never explored a reward
            return 0.0

        cpt = self.cpts['reward']
        parents = cpt['parents'] # gives "causal" parents of reward

        query = []
        for p in parents:
            val = state_dict.get(p)
            query.append(val) # lookup which value these parents have in current state

        try:
            # search for this value composition in the cpt table and look for the probability that you get a pos. reward
            prob = cpt['probs'].get(tuple(query), 0.0)
            return prob
        except:
            return 0.0


class CausalLearner:
    def __init__(self, dataset_path):
        self.df = pd.read_csv(dataset_path)
        self.cols = ['l_t', 'wp_t', 'nw_t', 'l_t1', 'wp_t1', 'nw_t1', 'reward']
        self.col_indices = {name: i for i, name in enumerate(self.cols)}

    def learn_all_models(self):
        # learns a model for every action
        actions = self.df['action'].unique() # list of in Data recorded actions
        models = {}

        print(f"Starte Causal Discovery für {len(actions)} Aktionen...")

        for action in actions:
            print(f"--- Lerne Modell für Aktion {action} ---")

            # 1. filter data
            # copies the table but only with important colums (from cols) and anly with current action (from loop)
            df_action = self.df[self.df['action'] == action][self.cols].copy()
            data = df_action.to_numpy() # convert dataframe to numpy array

            # 2. build super graph ( graph with every allowed edge )
            # start with setting everything to allowed (all to one)
            # and begin to forbid certain edges by setting them to zero
            n_vars = len(self.cols)
            super_graph = np.ones((n_vars, n_vars))

            #forbid edges from future to oresent
            for source in range(3, n_vars):  # t+1 Variablen
                for target in range(0, 3):  # t Variablen
                    super_graph[source, target] = 0

            # forbid edges, that reference themselfe (like nw -> nw)
            np.fill_diagonal(super_graph, 0)

            # 3. exact search
            # bic_exact_search delivers the dag_matrix
            dag_matrix, _ = bic_exact_search(data, super_graph=super_graph, verbose=False)

            # 4. learn parameters (CPTs)
            # generates conditional probability tables by computing the empirical distribution P(Node | Parents) from the data
            # it filters out future variables from the parent set to ensure the model predicts based only on current state information.
            cpts = self._fit_parameters(df_action, dag_matrix)

            # save Causal Model
            models[action] = CausalModel(action, dag_matrix, cpts, self.cols)

        #return dictionary with actions and the including Causal Model
        return models

    def _fit_parameters(self, df, dag):
        """
        leans the Cpt and saves them in a dictionary
        Format:
        {
            "Child_Variable_Name": {
                "parents": ["Parent_Var_1", "Parent_Var_2"],  # List of causal parents
                "probs": {                                    # The probability table
                    (Parent_Value_1, Parent_Value_2): {       # Condition (as tuple)
                        Child_Value_A: Probability,           # Outcome distribution
                        Child_Value_B: Probability
                    },
                    # ... other parent value combinations
                }
            },
            # ... other variables (child nodes)
        }
        """
        cpts = {}
        for i, child_name in enumerate(self.cols):
            # Finde Eltern
            parents_indices = np.where(dag[:, i] == 1)[0]
            parent_names = [self.cols[p] for p in parents_indices]

            # deleten every parents that ends with 1 -> because we only look on parents from the present to predict the child in the future.
            parent_names = [p for p in parent_names if not p.endswith('1')]

            if len(parent_names) == 0:
                # No parents: P(X)
                # Wrap in an empty tuple key () to ensure consistent access structure
                probs = df[child_name].value_counts(normalize=True).to_dict()
                cpts[child_name] = {'parents': [], 'probs': {(): probs}}
            else:
                # With parents: P(X | Parents)
                # 1. Count occurrences
                counts = df.groupby(parent_names)[child_name].value_counts(normalize=True)
                # 2. Reshape: Move child values to columns (unstack)
                # fill_value=0 ensures that 0% probabilities are explicitly represented
                prob_df = counts.unstack(fill_value=0)
                # 3. Convert to dictionary: {Index: {Column: Value}}
                probs_dict = prob_df.to_dict('index')
                cpts[child_name] = {'parents': parent_names, 'probs': probs_dict}

        return cpts