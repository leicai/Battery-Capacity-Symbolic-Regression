import os
import math
import random
import operator
import argparse
from functools import partial
import numpy as np
import numpy
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
from scipy import signal
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx
from deap import algorithms, base, creator, tools, gp
from config import cfg_from_yaml_file, cfg


plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 14

def read_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--model_file', type=str, default='cfgs/cell.yaml')
    args = parser.parse_args()
    cfg_from_yaml_file(args.model_file, cfg)
    return cfg


def get_points(model_mapper, num_values):
    if model_mapper is not None:
        points = numpy.linspace(*model_mapper, num_values).tolist()
    else:
        points = numpy.arange(1, num_values + 1).tolist()
    return points

def protected_div(left, right):
    try:
        return left / right
    except ZeroDivisionError:
        return 1

def create_primitive_tree():
    pset = gp.PrimitiveSet("MAIN", 1)

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(protected_div, 2)
    pset.addPrimitive(math.sin, 1)
    pset.addPrimitive(math.cos, 1)
    pset.addTerminal(1)
    pset.addTerminal(2)
    pset.addTerminal(3)
    pset.addPrimitive(operator.neg, 1)
    pset.addEphemeralConstant("rand101", partial(random.randint, -1, 1))
    pset.renameArguments(ARG0='x')

    return pset

def create_toolbox(creator, pset):
    toolbox = base.Toolbox()

    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=2)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))

    return toolbox

def init_symbolic_regression_for_data(toolbox, known_indices, known_values):

    def huber_loss(y_true, y_pred, delta=1.0):
        error = y_true - y_pred
        return np.where(np.abs(error) <= delta,
                        0.5 * error ** 2,
                        delta * (np.abs(error) - 0.5 * delta))

    def eval_sym_reg(individual):
        func = toolbox.compile(expr=individual)
        errors = [func(x) for x in known_indices]

        loss_huber = huber_loss(np.array(known_values), np.array(errors))
        loss_mae = mean_absolute_error(np.array(known_values), np.array(errors))

        weights = np.array([0.7, 0.3])
        combined_loss = weights[0] * np.mean(loss_huber) + weights[1] * loss_mae

        return combined_loss,

    toolbox.register("evaluate", eval_sym_reg)
    return toolbox

def symbolic_data_regression_experiments(cfg, known_indices, known_values, times, capacities):
    result_indiv = []
    result_rmse = []
    predicted_value = []

    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

    for i in range(times):
        pset = create_primitive_tree()
        toolbox = create_toolbox(creator, pset)
        toolbox = init_symbolic_regression_for_data(toolbox, known_indices, known_values)

        pop = toolbox.population(n=200)
        hof = tools.HallOfFame(1)

        stats_fit = tools.Statistics(lambda ind: ind.fitness.values)
        mstats = tools.MultiStatistics(fitness=stats_fit)
        mstats.register("avg", numpy.mean)

        pop, log = algorithms.eaSimple(
            pop, toolbox,
            0.005, 0.1,
            10000,
            stats=mstats,
            halloffame=hof,
            verbose=True
        )

        best = tools.selBest(pop, k=1)
        best_func = toolbox.compile(expr=best[0])
        best_indiv = best[0]

        all_points = get_points(cfg.emprical_model.mapper, len(capacities))
        predicted_value = [best_func(x) for x in all_points]

        rmse = mean_squared_error(predicted_value, capacities, squared=False)

        result_indiv.append(best.__str__())
        result_rmse.append(rmse)

    return result_indiv, result_rmse, predicted_value, best_indiv

def plot_tree(individual):
    nodes, edges, labels = gp.graph(individual)

    G = nx.Graph()
    G.add_edges_from(edges)

    pos = nx.nx_agraph.graphviz_layout(
        G, prog="dot",
        args='-Gmindist=0.1 -Gnodesep=0.2 -Granksep=0.5'
    )

    plt.figure(figsize=(10, 5))
    nx.draw(
        G, pos,
        with_labels=True,
        labels=labels,
        node_color="lightblue",
        node_size=300,
        font_size=8,
        font_weight='bold',
        font_color='black'
    )
    plt.show()

def inverse_transform_values(scaler, values):
    return scaler.inverse_transform(values)

def load_known_points(csv_path):
    df = pd.read_csv(csv_path)
    indices = df["index"].tolist()
    values = df["value"].tolist()
    return indices, values

def load_capacity_data(cfg):
    data_path = os.path.join(cfg.data_path, cfg.train_battery_data, 'capacity.csv')
    capacities = pd.read_csv(data_path, header=None).values

    value_scaler = MinMaxScaler()
    capacities_scaled = np.squeeze(value_scaler.fit_transform(capacities)).tolist()
    return capacities, capacities_scaled, value_scaler


def load_known_points_scaled(csv_path):
    index_scaler = MinMaxScaler()
    value_scaler = MinMaxScaler()

    known_indices_raw, known_values_raw = load_known_points(csv_path)

    known_indices = np.squeeze(
        index_scaler.fit_transform(np.array(known_indices_raw).reshape(-1, 1))
    ).tolist()

    known_values = np.squeeze(
        value_scaler.fit_transform(np.array(known_values_raw).reshape(-1, 1))
    ).tolist()

    return known_indices, known_values, index_scaler, value_scaler


def run_symbolic_regression(cfg, known_indices, known_values, capacities_scaled, times=1):
    result_indiv, result_rmse, predicted_value, best_indiv = symbolic_data_regression_experiments(
        cfg, known_indices, known_values, times, capacities_scaled
    )
    return result_indiv, result_rmse, predicted_value, best_indiv


def visualize_results(capacities, predicted_value, best_indiv, value_scaler):
    plot_tree(best_indiv)

    predicted_value = np.array(predicted_value).reshape(-1, 1)
    predicted_value = value_scaler.inverse_transform(predicted_value)

    plt.figure(figsize=(12, 4))
    plt.plot(capacities, linewidth=2, label='True Capacity', color='blue')
    plt.plot(predicted_value, linewidth=2, label='Predicted Capacity', color='red')
    plt.grid(True)
    plt.xlabel('Cycle Number')
    plt.ylabel('Capacity (Ah)')
    plt.legend()
    plt.show()


def main():
    cfg = read_config()

    capacities, capacities_scaled, value_scaler = load_capacity_data(cfg)
    known_csv_path = os.path.join(os.path.dirname(__file__), "data", "known_points.csv")
    known_indices, known_values, index_scaler, _ = load_known_points_scaled(known_csv_path)
    result_indiv, result_rmse, predicted_value, best_indiv = run_symbolic_regression(
        cfg, known_indices, known_values, capacities_scaled, times=1
    )
    visualize_results(capacities, predicted_value, best_indiv, value_scaler)


if __name__ == "__main__":
    main()
