"""
Trabajo de Curso - Módulo 3
Búsqueda y optimización mediante un Algoritmo Genético
Selección de características para un clasificador SVM.

Autora: Merlyn Amat Fleitas
Grupo: 401
Facultad: FTE

Ejecución:
    python algoritmo_genetico.py

El programa genera:
    resultados_comparacion.csv
    mejores_caracteristicas.txt
    evolucion_ag.png
    resumen_ejecucion.txt
"""

import argparse
import csv
import random
import time
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Configuración descrita en el informe
TEST_SIZE = 0.25
N_SPLITS = 5
POPULATION_SIZE = 20
GENERATIONS = 20
ELITE_SIZE = 2
TOURNAMENT_SIZE = 3
CROSSOVER_PROBABILITY = 0.8
MUTATION_PROBABILITY = 1 / 30
RANDOM_SEARCH_EVALUATIONS = 400
SEEDS = [0, 1, 2, 3, 4]
PENALTY = 0.01


def create_model():
    """Pipeline de estandarización y SVM con núcleo RBF."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf")),
    ])


def load_data():
    """
    Carga Breast Cancer Wisconsin (Diagnostic).
    En scikit-learn, target 0 = malignant y target 1 = benign.
    Se conserva la codificación original del conjunto de datos.
    """
    dataset = load_breast_cancer()
    X = dataset.data
    y = dataset.target
    feature_names = np.asarray(dataset.feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=42,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, feature_names


def make_fitness_function(X_train, y_train):
    """Construye la función de aptitud con caché para no repetir cálculos."""

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    @lru_cache(maxsize=None)
    def cached_fitness(chromosome):
        selected = np.flatnonzero(np.asarray(chromosome, dtype=int))
        if len(selected) == 0:
            return 0.0

        model = create_model()
        scores = cross_val_score(
            model,
            X_train[:, selected],
            y_train,
            cv=cv,
            scoring="f1",
            n_jobs=1,
        )
        return float(np.mean(scores) - PENALTY * (len(selected) / X_train.shape[1]))

    def fitness(chromosome):
        # La caché utiliza tuplas porque las listas no son hashables.
        return cached_fitness(tuple(int(bit) for bit in chromosome))

    return fitness


def tournament_selection(population, fitness, rng):
    """Selecciona el mejor de tres individuos elegidos al azar."""
    contestants = rng.sample(population, TOURNAMENT_SIZE)
    return max(contestants, key=fitness)


def uniform_crossover(parent1, parent2, rng):
    """Cruce uniforme entre dos cromosomas."""
    if rng.random() >= CROSSOVER_PROBABILITY:
        return parent1.copy(), parent2.copy()

    child1, child2 = [], []
    for gene1, gene2 in zip(parent1, parent2):
        if rng.random() < 0.5:
            child1.append(gene1)
            child2.append(gene2)
        else:
            child1.append(gene2)
            child2.append(gene1)
    return child1, child2


def mutate(chromosome, rng):
    """Invierte cada bit con probabilidad 1/30."""
    mutated = chromosome.copy()
    for i in range(len(mutated)):
        if rng.random() < MUTATION_PROBABILITY:
            mutated[i] = 1 - mutated[i]
    # Evita cromosomas vacíos.
    if sum(mutated) == 0:
        mutated[rng.randrange(len(mutated))] = 1
    return mutated


def run_genetic_algorithm(fitness, n_features, seed):
    """Ejecuta el AG y devuelve el mejor cromosoma y su curva de aptitud."""
    rng = random.Random(seed)
    population = [
        [rng.randint(0, 1) for _ in range(n_features)]
        for _ in range(POPULATION_SIZE)
    ]

    # Evita individuos vacíos en la población inicial.
    for individual in population:
        if sum(individual) == 0:
            individual[rng.randrange(n_features)] = 1

    history = []

    for _ in range(GENERATIONS):
        population.sort(key=fitness, reverse=True)
        history.append(fitness(tuple(population[0])))

        next_population = [
            individual.copy()
            for individual in population[:ELITE_SIZE]
        ]

        while len(next_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population, fitness, rng)
            parent2 = tournament_selection(population, fitness, rng)
            child1, child2 = uniform_crossover(parent1, parent2, rng)

            next_population.append(mutate(child1, rng))
            if len(next_population) < POPULATION_SIZE:
                next_population.append(mutate(child2, rng))

        population = next_population

    population.sort(key=fitness, reverse=True)
    best = population[0]
    history.append(fitness(tuple(best)))
    return best, history


def evaluate_test(chromosome, X_train, y_train, X_test, y_test):
    """Evalúa una selección final en el conjunto de prueba reservado."""
    selected = np.flatnonzero(np.asarray(chromosome, dtype=int))
    model = create_model()
    model.fit(X_train[:, selected], y_train)
    predictions = model.predict(X_test[:, selected])
    return f1_score(y_test, predictions), len(selected)


def random_search(fitness, n_features, seed, evaluations=RANDOM_SEARCH_EVALUATIONS):
    """Busca el mejor subconjunto entre 400 cromosomas aleatorios."""
    rng = random.Random(seed + 10000)
    best = None
    best_fitness = -1.0
    seen = set()

    while len(seen) < evaluations:
        chromosome = tuple(rng.randint(0, 1) for _ in range(n_features))
        if sum(chromosome) == 0 or chromosome in seen:
            continue
        seen.add(chromosome)
        value = fitness(chromosome)
        if value > best_fitness:
            best_fitness = value
            best = chromosome

    return list(best)


def main():
    parser = argparse.ArgumentParser(description="Selección de características mediante AG y SVM.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Prueba rápida: reduce generaciones y evaluaciones para comprobar la instalación.",
    )
    args = parser.parse_args()

    global GENERATIONS, RANDOM_SEARCH_EVALUATIONS
    if args.quick:
        GENERATIONS = 2
        RANDOM_SEARCH_EVALUATIONS = 10

    X_train, X_test, y_train, y_test, feature_names = load_data()

    # Se conserva la codificación original de scikit-learn:
    # 0 = maligno y 1 = benigno. El F1 se calcula con la clase positiva 1,
    # de forma coherente con scoring="f1" y con la métrica del experimento.

    # Modelo base con las 30 características.
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    baseline_cv = cross_val_score(
        create_model(), X_train, y_train, cv=cv, scoring="f1", n_jobs=1
    ).mean()
    baseline_test, _ = evaluate_test(
        [1] * X_train.shape[1], X_train, y_train, X_test, y_test
    )

    rows = [{
        "metodo": "Todas las variables",
        "semilla": "-",
        "n_variables": X_train.shape[1],
        "f1_validacion_cruzada": baseline_cv,
        "f1_prueba": baseline_test,
        "aptitud": "",
    }]

    all_histories = []
    best_overall = None
    best_overall_fitness = -1.0
    start_total = time.time()

    # La función de aptitud y su caché se comparten entre semillas.
    # Así no se vuelve a entrenar el mismo subconjunto varias veces.
    fitness = make_fitness_function(X_train, y_train)

    print("\\nEjecutando búsqueda aleatoria de 400 subconjuntos...")
    random_best = random_search(
        fitness, X_train.shape[1], 0, RANDOM_SEARCH_EVALUATIONS
    )
    random_cv = np.mean(cross_val_score(
        create_model(),
        X_train[:, np.flatnonzero(random_best)],
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=1,
    ))
    random_test, random_count = evaluate_test(
        random_best, X_train, y_train, X_test, y_test
    )
    rows.append({
        "metodo": "Búsqueda aleatoria",
        "semilla": 0,
        "n_variables": random_count,
        "f1_validacion_cruzada": random_cv,
        "f1_prueba": random_test,
        "aptitud": fitness(tuple(random_best)),
    })

    for seed in SEEDS:
        print(f"\\nEjecutando algoritmo genético con semilla {seed}...")
        ga_best, history = run_genetic_algorithm(
            fitness, X_train.shape[1], seed
        )
        all_histories.append(history)
        ga_cv = np.mean(cross_val_score(
            create_model(),
            X_train[:, np.flatnonzero(ga_best)],
            y_train,
            cv=cv,
            scoring="f1",
            n_jobs=1,
        ))
        ga_test, ga_count = evaluate_test(
            ga_best, X_train, y_train, X_test, y_test
        )
        ga_fitness = fitness(tuple(ga_best))

        rows.append({
            "metodo": "Algoritmo genético",
            "semilla": seed,
            "n_variables": ga_count,
            "f1_validacion_cruzada": ga_cv,
            "f1_prueba": ga_test,
            "aptitud": ga_fitness,
        })

        if ga_fitness > best_overall_fitness:
            best_overall_fitness = ga_fitness
            best_overall = ga_best.copy()

        print(
            f"AG: {ga_count} variables | "
            f"F1-CV={ga_cv:.4f} | F1-prueba={ga_test:.4f}"
        )

    # Promedio de las cinco ejecuciones del AG.
    ga_rows = [r for r in rows if r["metodo"] == "Algoritmo genético"]
    rows.append({
        "metodo": "AG - promedio",
        "semilla": "-",
        "n_variables": np.mean([r["n_variables"] for r in ga_rows]),
        "f1_validacion_cruzada": np.mean([r["f1_validacion_cruzada"] for r in ga_rows]),
        "f1_prueba": np.mean([r["f1_prueba"] for r in ga_rows]),
        "aptitud": np.mean([r["aptitud"] for r in ga_rows]),
    })

    # Guardar tabla CSV.
    with open("resultados_comparacion.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Guardar características del mejor individuo encontrado.
    selected_names = feature_names[np.flatnonzero(best_overall)]
    with open("mejores_caracteristicas.txt", "w", encoding="utf-8") as file:
        file.write("Mejor subconjunto encontrado por el Algoritmo Genético\n\n")
        for name in selected_names:
            file.write(f"- {name}\n")
        file.write(f"\nTotal de características: {len(selected_names)}\n")

    # Gráfica: promedio de la mejor aptitud por generación.
    histories = np.asarray(all_histories)
    mean_history = histories.mean(axis=0)
    plt.figure(figsize=(9, 5))
    for i, history in enumerate(all_histories):
        plt.plot(range(len(history)), history, marker="o", linewidth=1, label=f"Semilla {SEEDS[i]}")
    plt.plot(
        range(len(mean_history)),
        mean_history,
        color="black",
        linewidth=2.5,
        linestyle="--",
        label="Promedio",
    )
    plt.xlabel("Generación")
    plt.ylabel("Mejor aptitud")
    plt.title("Evolución de la aptitud del Algoritmo Genético")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("evolucion_ag.png", dpi=160)
    plt.close()

    elapsed = time.time() - start_total
    with open("resumen_ejecucion.txt", "w", encoding="utf-8") as file:
        file.write("TRABAJO DE CURSO - MÓDULO 3\n")
        file.write("Algoritmo Genético para selección de características\n")
        file.write("Autora: Merlyn Amat Fleitas | Grupo 401 | Facultad FTE\n\n")
        file.write(f"F1-CV del modelo base: {baseline_cv:.4f}\n")
        file.write(f"F1 de prueba del modelo base: {baseline_test:.4f}\n")
        file.write(f"Tiempo total: {elapsed:.2f} segundos\n")
        file.write(f"Características del mejor AG: {len(selected_names)}\n")
        file.write("Archivos generados: resultados_comparacion.csv, mejores_caracteristicas.txt, evolucion_ag.png\n")
        file.write("\nNota: los valores pueden variar ligeramente según las versiones de las bibliotecas.\n")

    print("\nEjecución terminada.")
    print(f"Modelo base: F1-CV={baseline_cv:.4f} | F1-prueba={baseline_test:.4f}")
    print(f"Mejor AG: {len(selected_names)} características")
    print("Se generaron los archivos CSV, TXT y PNG en esta carpeta.")


if __name__ == "__main__":
    main()
