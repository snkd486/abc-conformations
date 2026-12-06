# ---- IMPORT MODULES

import copy
import random
import sys
from collections import defaultdict
import time
import numpy as np

# ---- BEE CLASS

class FailedBee(Exception):
    pass

class Bee(object):
    """ Creates a bee object. """

    def __init__(self, lower, upper, fun, pickle, funcon=None):
        """
        Initialise random bee object

        Parameters:
        - lower (float): lower limit of the range of solutions.
        - upper (float): upper limit of the range of solutions.
        - fun (function): Function for converting the vector of dihedral angles into energy.
        - pickle (float): Object containing information about molecule.

        Returns:
        - float: Minimum RMSD.
        """
        self._random(lower, upper)
        self.pickle = pickle
            
        self.value, self.fitness = fun(self.vector, self.pickle)
        self.counter = 0

    def _random(self, lower, upper):
        """Initialises a solution vector randomly."""

        self.vector = []
        for i in range(len(lower)):
            self.vector.append(lower[i] + random.random() * (upper[i] - lower[i]))

class BeeHive(object):


    def __init__(
        self,
        Type, 
        lower,
        upper,
        fun,
        numb_bees,
        max_itrs,
        max_trials,
        threshold,
        grid,
        last_population,
        chosen_index,
        last_counter,
        allbees,
        allindexes,
        visited,
        pickle,
        glob_exists,
        seed=None,
        max_time=300
    ):
        """
        Parameters:
        - lower (list): lower bound of angles vector
        - upper (list): upper bound of angles vector
        - fun (function): function converting vector of molecule dihedral angles to Energy and Fitness Function
        - numb_bees (int): Number of bees, simultaneously flying above the PES
        - max_itrs (int): Number of algorithm iterations
        - max_trials (int): Maximum number of trials.
        - threshold (int): Minimum difference between the components of two vectors
        - last_population (list): Population of bees in the end of last algorithm work.
        - chosen_index (int): Index of the best bee of last algorithm work.
        - last_counter (list): Counter of failed improvement attempts during last algorithm work.
        - allbees (list): All vectors that lead to an unbroken molecule.
        - allindexes (list): Indexes of 'allbees' list which correspond to best conformations on every algorithm work
        - visited (list): All vectors found, including those leading to broken molecules
        - pickle (str): Path to pickle file containing required molecule parameteres.
        - glob_exists (bool): Determins type of search. "Global" if False and "Local" if True.
        - seed (int): variable for random.seed
        """

        assert len(upper) == len(lower)
        self.alltime = time.time()
        self.Type = Type
        self.lower = lower
        self.upper = upper
        self.evaluate = fun
        self.size = numb_bees
        self.dim = len(lower)
        self.max_itrs = max_itrs   
        self.max_trials = max_trials
        self.pickle = pickle
        self.threshold = threshold
        
        # ДОБАВЛЯЕМ АТРИБУТЫ ДЛЯ КОНТРОЛЯ ВРЕМЕНИ
        self.start_time = time.time()  # Время начала работы алгоритма
        self.max_time = max_time  # таймаут поиска в секундах
        
        self.ladder_time = 0
        self.grid_time = 0
        self.grid = grid
        self.conf_time = 0
        
        self.allbees = allbees
        self.allindexes = allindexes
        self.visited = visited
        self.last_population = last_population
        self.chosen_index = chosen_index
        self.last_counter = last_counter
        
        if seed is None:
            self.seed = random.randint(0, 1000)
        else:
            self.seed = seed
        print(f'seed: {self.seed}')
        random.seed(self.seed)

        self.population = []
        self.calculation_counter = 0
        self.failed_ladder_attempts = 0
        
        
        self.currentbees = []
        self.currentindex = 0
        self.failed_attempts = 0
        
        self.best = sys.float_info.min
        self.solution = [0] * self.dim
        self.best_index = 0
        
        if self.Type == 'Local':
            for i in range(len(self.population)):
                self.population[i] = self.last_population[i]            
            newbees = []
            if self.chosen_index is not None:
                while len(newbees) < 1:
                    t = time.time()
                    newbee = Bee(lower, upper, fun, pickle)
                    self.conf_time += time.time()-t
                    print(newbee.vector)
                    if self.add_vector(newbee.vector) == False or newbee.value == 0:
                        continue
                    else:
                        self.calculation_counter += 1
                        self.failed_ladder_attempts = 0
                        newbees.append(newbee)
                self.population[self.chosen_index] = newbees[0]
                self.population[self.chosen_index].counter = 0
            
                
                for i in range(len(self.population)):
                    if i != self.chosen_index:
                        self.population[i].counter = self.last_counter[i]
            
            else:
                for i in range(len(self.population)):
                        self.population[i].counter = 0              
            
            
                for i in self.population:
                    i.value, i.fitness = self.evaluate(i.vector, self.pickle)
                self.compute_local_probability()
                
        elif Type == 'Global':
            init_attempts = 0
            while len(self.population) < self.size and init_attempts < 200:
                init_attempts += 1
                print('INITIAL HIVE')
                t = time.time()
                newbee = Bee(lower, upper, fun, pickle)
                self.conf_time += time.time()-t
                print(np.around(newbee.vector, decimals=4))
                if self.add_vector(newbee.vector) == False or newbee.value == 0:
                    continue
                else:
                    self.calculation_counter += 1
                    self.failed_ladder_attempts = 0
                    self.population.append(newbee)
                    self.visited.append(newbee.vector)
            if not self.population:
                raise FailedBee('No valid initial bees could be generated')
            
            self.currentbees.extend([bee for bee in self.population])
            self.find_best()

            self.compute_global_probability()

    def _get_keys(self, vector):

        keys = []
        for i in range(len(vector)):
            key = int(vector[i] / self.threshold)
            keys.append(key)
        return [tuple(keys)]
    
    def add_vector(self, new_vector):

        keys = self._get_keys(new_vector)
        t = time.time()

        for key in keys:
            for vector in self.grid[key]:
                if all(abs(v1 - v2) < self.threshold for v1, v2 in zip(vector, new_vector)):
                    print("Similar vector already exists.")
                    self.grid_time += time.time() - t
                    return False
        for key in keys:
            self.grid[key].append(new_vector)
        self.grid_time += time.time() - t
        return True    
    
            
    def run(self):
        """Runs an Artificial Bee Colony (ABC) algorithm."""
        for itr in range(self.max_itrs):
            self.write_iteration(itr)

            self.write_current_data()
            self.write_send_employee(itr)
            for index in range(self.size):
                print('EMPLOYEE:', index)
                self.send_employee(index)
            self.write_current_data()
            self.write_end_send_employee(itr)

            self.write_send_onlooker(itr)
            self.send_onlookers()
            self.write_current_data()
            self.write_end_send_onlooker(itr)

            self.write_send_scout(itr)
            self.send_scout()
            self.write_current_data()
            self.write_end_send_scout(itr)
            
            self.find_best()
            self.write_best_on_iteration(itr)
            print('current vectors:', np.around([bee.vector for bee in self.population], decimals=4))
        self.counter = [bee.counter for bee in self.population]
        print('current vectors:', np.around([bee.vector for bee in self.population], decimals=4))
        print("BEST ON ITERATION:", np.around(self.solution, decimals=4))
        print( "self.best_index", self.best_index)
        print('ladder time:', self.ladder_time)
        print('grid time:', self.grid_time)
        print('conf time:', self.conf_time)
        print('all time:', time.time()-self.alltime)
        self.allindexes.append(len(self.allbees) + self.currentindex)
        self.allbees.extend(self.currentbees)


    def find_best(self):
        """Finds current best bee candidate."""
        values = [bee.value for bee in self.population]
        fitnesses = [bee.fitness for bee in self.population]
        index_fit = fitnesses.index(max(fitnesses))
        print("values:", np.around(values, decimals=5))
        print("fitnesses:", np.around(fitnesses, decimals=5))
        print("best fit:", np.around(fitnesses[index_fit], decimals=5))

        if fitnesses[index_fit] > self.best:
            self.best = fitnesses[index_fit]
            self.solution = self.population[index_fit].vector
            self.best_index = index_fit

            current_vectors = [bee.vector for bee in self.currentbees]
            self.currentindex = current_vectors.index(self.solution)

    def compute_global_probability(self):
        """
        Computing probability of every bee in population of being chosen. 
        Probability calculation is based on current population and depends on 
        best and worst conformations. Used in global minumum search
        
        Returns:
        - list: probabilities of being chosen by onlooker bee
        
        """
        values = [bee.value for bee in self.population]
        best, worst = abs(min(values)), abs(max(values))
        if best == worst:
            self.probas = [1.0] * len(values)
        else:
            self.probas = [0.2 + 0.8 * (abs(v) - worst) / (best - worst) for v in values]

        return [sum(self.probas[: i + 1]) for i in range(self.size)] 
    
    
    # def compute_local_probability(self):
    #     """
    #     Computing probability of every bee in population of being chosen. 
    #     Probability calculation depends on global conformation's energy. 
    #     Used in local minumum search
        
    #     Returns:
    #     - list: probabilities of being chosen by onlooker bee
    #     """
    #     values = [bee.fitness for bee in self.population]
    #     max_values = max(values)

    #     self.probas = [0.9 * v / max_values + 0.1 for v in values]
    #     print(
    #         "Computing probability of being chosen. Depends on type of search",
    #         f"based on fitness: {values}",
    #         f"Probabilities {np.around(self.probas, decimals = 4)}",
    #         sep="\n",
    #     )

    #     return [sum(self.probas[: i + 1]) for i in range(self.size)]
    
    def compute_local_probability(self):
        """
        Computing probability of every bee in population of being chosen. 
        Probability calculation depends on global conformation's energy. 
        Used in local minumum search
        
        Returns:
        - list: cumulative probabilities of being chosen by onlooker bee
        """
        # Отладочная информация
        print(f"DEBUG: Population size: {len(self.population)}")
        print(f"DEBUG: Type of search: {self.Type}")
        
        # Проверяем, что популяция не пустая
        if not self.population:
            print("ERROR: Population is empty! Cannot compute probabilities.")
            self.probas = []
            return []
        
        # Собираем значения fitness, фильтруя некорректные значения
        values = []
        invalid_bees = 0
        
        for i, bee in enumerate(self.population):
            if hasattr(bee, 'fitness') and bee.fitness is not None:
                try:
                    # Проверяем, что fitness - числовое значение
                    fitness_val = float(bee.fitness)
                    if not np.isnan(fitness_val) and np.isfinite(fitness_val):
                        values.append(fitness_val)
                    else:
                        print(f"WARNING: Bee {i} has invalid fitness value: {bee.fitness}")
                        invalid_bees += 1
                except (ValueError, TypeError) as e:
                    print(f"WARNING: Bee {i} has non-numeric fitness: {bee.fitness}, error: {e}")
                    invalid_bees += 1
            else:
                print(f"WARNING: Bee {i} missing fitness attribute or fitness is None")
                invalid_bees += 1
        
        # Отладочная информация
        print(f"DEBUG: Valid fitness values: {len(values)}, Invalid bees: {invalid_bees}")
        print(f"DEBUG: Fitness values: {values}")
        
        # Обрабатываем случай, когда нет valid значений fitness
        if not values:
            print("WARNING: No valid fitness values found in population. Using equal probabilities.")
            
            # Выводим подробную информацию о пчелах для отладки
            print("DEBUG: Detailed bee information:")
            for i, bee in enumerate(self.population):
                bee_info = f"Bee {i}: "
                if hasattr(bee, 'fitness'):
                    bee_info += f"fitness={bee.fitness}, "
                if hasattr(bee, 'energy'):
                    bee_info += f"energy={bee.energy}, "
                if hasattr(bee, 'position'):
                    bee_info += f"position_shape={np.array(bee.position).shape if bee.position is not None else 'None'}"
                print(bee_info)
            
            # Устанавливаем равные вероятности для всех пчел
            equal_prob = 1.0 / len(self.population)
            self.probas = [equal_prob] * len(self.population)
            print(f"DEBUG: Equal probabilities: {np.around(self.probas, decimals=4)}")
        else:
            # Нормальный расчет вероятностей
            max_values = max(values)
            min_values = min(values)
            
            print(f"DEBUG: Fitness range: min={min_values:.6f}, max={max_values:.6f}")
            
            # Если все значения fitness одинаковые
            if max_values == min_values:
                print("WARNING: All fitness values are equal. Using equal probabilities.")
                equal_prob = 1.0 / len(values)
                self.probas = [equal_prob] * len(values)
            else:
                # Нормализуем fitness значения и вычисляем вероятности
                self.probas = [0.9 * (v - min_values) / (max_values - min_values) + 0.1 for v in values]
            
            print(
                "Computing probability of being chosen. Depends on type of search",
                f"Based on fitness: {np.around(values, decimals=6)}",
                f"Probabilities: {np.around(self.probas, decimals=4)}",
                sep="\n",
            )
        
        # Проверяем, что количество вероятностей соответствует размеру популяции
        if len(self.probas) != len(self.population):
            print(f"ERROR: Probability list size ({len(self.probas)}) doesn't match population size ({len(self.population)})")
            # Создаем список по размеру популяции
            if self.population:
                equal_prob = 1.0 / len(self.population)
                self.probas = [equal_prob] * len(self.population)
            else:
                self.probas = []
        
        # Вычисляем кумулятивные вероятности
        if self.probas:
            cumulative_probas = [sum(self.probas[:i + 1]) for i in range(len(self.probas))]
            print(f"DEBUG: Cumulative probabilities: {np.around(cumulative_probas, decimals=4)}")
            return cumulative_probas
        else:
            print("ERROR: Cannot compute cumulative probabilities - probability list is empty")
            return []
                 
    def send_employee(self, index):
        """Send employee bees

        Parameters:
            index (int): index of upgraded bee in population
        """  
        zombee = copy.deepcopy(self.population[index])
        zombee.value, zombee.fitness = 0, 0
        attempts = 0
        while (zombee.value == 0 and zombee.fitness == 0) and attempts < 100:
            attempts += 1
            zombee = copy.deepcopy(self.population[index])
            d = random.randint(0, self.dim - 1)
            bee_ix = index
            while bee_ix == index:
                bee_ix = random.randint(0, self.size - 1)

            zombee.vector[d] = self.mutate(d, index, bee_ix)
            zombee.vector = self.check(zombee.vector)
            print(
                f"\nupgraded bee: {index}            another bee: {bee_ix}        dimension to change:{d}",
                f"upgraded bee: {np.around(self.population[index].vector, decimals =4)}",
                f"another bee: {np.around(self.population[bee_ix].vector, decimals =4)}",
                f"candidate bee: {np.around(zombee.vector, decimals =4)}\n",
                sep="\n",
            )
            if self.add_vector(zombee.vector) == False:
                continue
            else:
                
                self.failed_ladder_attempts = 0
                self.visited.append(copy.deepcopy(zombee.vector))
                t = time.time()
                zombee.value, zombee.fitness = self.evaluate(zombee.vector, self.pickle)
                self.conf_time += time.time()-t
                if zombee.value == 0:
                    print("Molecule crashes", end="\n")
                    continue
                else:
                    self.calculation_counter += 1
        if zombee.value == 0 and zombee.fitness == 0:
            print(f'Employee {index}: no valid candidate after {attempts} attempts, skipping')
            return
        self.currentbees.append(zombee)

        if zombee.fitness > self.population[index].fitness:
            self.population[index] = copy.deepcopy(zombee)
            self.population[index].counter = 0
            print(f"bee {index} upgraded", end="\n-------\n")
        else:
            self.population[index].counter += 1
            print(f"bee {index} stayed same", end="\n-------\n\n")

    def send_onlookers(self):
        """Send onlookers phase """
        numb_onlookers = 0
        beta = 0
        while numb_onlookers < self.size:
            print('ONLOOKER:', numb_onlookers)
            phi = random.random()
            beta += phi * max(self.probas)
            beta %= sum(self.probas)
            index = self.select(beta)
            print(
                f"phi: {np.around(phi, decimals = 4)}",
                f"beta: {np.around(beta, decimals = 4)}",
                f"selected bee: {index}",
                f"counter of chosen bee:{self.population[index].counter}",
                sep="\n",
            )
            self.send_employee(index)
            numb_onlookers += 1


    def select(self, beta):
        """selection of bee to improve based on improvement probability

        Parameters:
            beta (float): Fitness proportionate selection parameter
            
        Returns:
            index (int): index of bee to be upgraded by onlooker bee
        """  
        probas = self.compute_probability()
        print(f"probas:  {np.around(probas, decimals = 4)}")

        for index in range(self.size):
            if beta < probas[index]:
                return index
        return index



    # def send_scout(self):
    #     """Send scout bees"""
    #     bees_for_change = []
    #     for i in range(len(self.population)):
    #         if self.population[i].counter > self.max_trials:
    #             bees_for_change.append(i)
    #     if len(bees_for_change) > 0:
    #         newbees = []
    #         while len(newbees) < len(bees_for_change):
    #             t = time.time()
    #             newbee = Bee(self.lower, self.upper, self.evaluate, self.pickle)
    #             self.conf_time += time.time()-t
    #             if self.add_vector(newbee.vector) == False:
    #                 continue
    #             else:
    #                 self.failed_ladder_attempts = 0
    #                 self.visited.append(copy.deepcopy(newbee.vector))
    #                 if newbee.value == 0:
    #                      continue
    #                 else:
    #                     self.calculation_counter += 1
    #                     newbees.append(newbee)
    #                     self.currentbees.append(newbee)

    #         for index in range(len(bees_for_change)):
    #             self.population[bees_for_change[index]] = newbees[index]
    #             self.send_employee(bees_for_change[index])
    
    def send_scout(self):
        """Send scout bees with protection from infinite loop"""
        bees_for_change = []
        for i in range(len(self.population)):
            if self.population[i].counter > self.max_trials:
                bees_for_change.append(i)
        
        if len(bees_for_change) > 0:
            newbees = []
            max_attempts = 100  # Максимальное количество попыток создания новых пчел
            attempt_count = 0
            
            while len(newbees) < len(bees_for_change) and attempt_count < max_attempts:
                # Проверяем время выполнения
                if time.time() - self.start_time > self.max_time:
                    print("Прерывание scout по таймауту")
                    break
                    
                t = time.time()
                newbee = Bee(self.lower, self.upper, self.evaluate, self.pickle)
                self.conf_time += time.time() - t
                
                if self.add_vector(newbee.vector) == False:
                    attempt_count += 1
                    continue
                else:
                    self.failed_ladder_attempts = 0
                    self.visited.append(copy.deepcopy(newbee.vector))
                    if newbee.value == 0:
                        attempt_count += 1
                        continue
                    else:
                        self.calculation_counter += 1
                        newbees.append(newbee)
                        self.currentbees.append(newbee)
                        attempt_count = 0  # Сбрасываем счетчик при успешном создании

            # Если не удалось создать достаточно новых пчел
            if len(newbees) < len(bees_for_change):
                print(f"Warning: Created only {len(newbees)} new bees out of {len(bees_for_change)} needed")
                print(f"After {attempt_count} attempts")
                
                # Используем только те пчелы, которые были созданы
                bees_for_change = bees_for_change[:len(newbees)]

            # Заменяем только тех пчел, для которых есть замены
            for index in range(len(bees_for_change)):
                self.population[bees_for_change[index]] = newbees[index]
                # Проверяем время перед вызовом send_employee
                if time.time() - self.start_time > self.max_time:
                    print("Прерывание перед send_employee в scout")
                    break
                self.send_employee(bees_for_change[index])

    def mutate(self, dim, current_bee, other_bee):
        """
        mutation of one component of the vector to explore the vicinity of the PES

        Parameters:
            dim (int): Fitness proportionate selection parameter
            current_bee (int): index of current bee
            other_bee (int): index of another bee to cross-over
            
        Returns:
        list: new mutated vector
        """
        return self.population[current_bee].vector[dim] + (
            random.random() - 0.5
        ) * 2 * (
            self.population[current_bee].vector[dim]
            - self.population[other_bee].vector[dim]
        )

    
    def compute_probability(self):
        """choosing probability calculating function depending on type of search"""
        if self.Type == 'Global':
            return self.compute_global_probability()
        elif self.Type == 'Local':
            return self.compute_local_probability()
        
    def check(self, vector):
        """
        Check and correct the bounds of solution vector

        Parameters:
        - vector (list): vector to check and correct bounds
        
        Returns:
        - vector (list): vector with corrected bounds
        """

        for i in range(self.dim):

            if vector[i] < self.lower[i]:
                vector[i] = (np.absolute(vector[i]) - 180) % 360
            elif vector[i] > self.upper[i]:
                vector[i] = -(360 - vector[i]) % -360
        return vector


    def ladder_registration(self, candidate, visited_list, threshold):
        """
        Check the diversity condition of new conformation

        Parameters:
        - candidate (list): vector to pass diversity condition
        - visited_list (list): list of all vectors checked before the current vector
        - threshold (float): Minimum difference between the components of candidate and every vector in visited_list
        
        Returns:
        - bool: returns whether the diversity condition is satisfied
        """
        t = time.time()
        for i in range(self.dim):
            step = []
            for visited in visited_list:
                if np.abs(candidate[i] - visited[i]) < threshold:
                    step.append(visited)
            visited_list = step
            if len(visited_list) == 0:
                self.ladder_time += time.time() - t
                return True
            else:
                continue
        print(
            f"{np.around(candidate, decimals=4)} crashed with {np.around(visited_list[0], decimals=4)}"
        )
        print("Space have been discovered before", end="\n\n")
        self.failed_ladder_attempts += 1
        if self.failed_ladder_attempts == 30:
            raise FailedBee
        self.ladder_time += time.time() - t
        return False

    def write_current_data(self):
        print('Energies:', np.around([bee.value for bee in self.population], decimals=5))
        print('FF:', np.around([bee.fitness for bee in self.population], decimals=5))
        print('Probabilities', np.around(self.compute_probability(), decimals=5))

    def write_iteration(self, itr):
        text = f"ITERATION {itr}"
        text_centered = text.center(90, "_")
        print(text_centered)

    def write_send_employee(self, itr):
        text = f"{itr} SEND_EMPLOYEE {itr}"
        text_centered = text.center(90, "-")
        print(text_centered)

    def write_end_send_employee(self, itr):
        text = f"{itr} END_SEND_EMPLOYEE {itr}"
        text_centered = text.center(90, "-")
        print(text_centered)

    def write_send_onlooker(self, itr):
        text = f"{itr} SEND_ONLOOKERS {itr}"
        text_centered = text.center(90, "-")
        print(text_centered)

    def write_end_send_onlooker(self, itr):
        text = f"{itr} END_SEND_ONLOOKERS {itr}"
        text_centered = text.center(90, "-")
        print(text_centered)

    def write_send_scout(self, itr):
        text = f"{itr} SEND_SCOUT {itr}"
        text_centered = text.center(90, "-")
        print(text_centered)

    def write_end_send_scout(self, itr):
        text = f"{itr} END_SEND_SCOUT {itr}"
        text_centered = text.center(90, "-")
        print(text_centered)

    def write_best_on_iteration(self, itr):
        text = f"{itr} best on iteration   {np.around(self.best,  decimals=4)}   {np.around(self.solution, decimals=4)} {itr}"
        text_centered = text.center(90, "-")
        print(text_centered)
