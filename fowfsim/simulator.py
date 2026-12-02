from floris import FlorisModel
from floris.core import State, TurbineGrid
from abc import ABC, abstractmethod
from pathlib import Path

import json
import numpy as np
import moorpy as mp
import floris.flow_visualization as flowviz
import floris.layout_visualization as layoutviz
import matplotlib.pyplot as plt
import warnings
import yaml
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator

AVAILABLE_FARM_MODELS = [
    'floris'
]

AVAILABLE_MOORING_MODELS = [
    'moorpy',
    'lookup',
]

DEFAULT_MOORING_TABLE = (
    Path(__file__).resolve().parent / 'data' / 'NREL5MW_Mooring_Table.npz'
)

# interpolation of the mooring lookup table
MOORING_TABLE_INTERP_METHODS = ('cubic', 'linear')


def make_table_interpolator(fx, fy, values, method='cubic'):
    '''
    interpolant of a table sampled on the (fx, fy) grid

    :param method: 'cubic' (C2 bicubic spline through every node, smooth
        gradients) or 'linear' (bilinear, slope jumps at the grid lines)
    :return: callable mapping points (N, 2) to values (N,)
    '''
    fx = np.asarray(fx, dtype=float)
    fy = np.asarray(fy, dtype=float)
    values = np.asarray(values, dtype=float)
    if method == 'cubic':
        spl = RectBivariateSpline(fx, fy, values, kx=3, ky=3, s=0)
        return lambda pts: spl.ev(np.asarray(pts)[:, 0], np.asarray(pts)[:, 1])
    if method == 'linear':
        return RegularGridInterpolator(
            (fx, fy),
            values,
            method='linear',
            bounds_error=False,
            fill_value=None,
        )
    raise ValueError(
        f'unknown mooring table interpolation {method!r}; '
        f'use one of {MOORING_TABLE_INTERP_METHODS}'
    )

# defaults for the coupled wake / mooring repositioning solve
DEFAULT_SOLVER_OPTIONS = dict(
    method='anderson', # 'anderson' or 'relaxation'
    max_iter=20,       # max FLORIS evaluations per solve
    tol=1e-1,          # [m] on ||G(x) - x||
    m=3,               # Anderson memory
    beta=1.0,          # Anderson mixing
    alpha=0.5,         # relaxation factor (method='relaxation' only)
)

class FOWFSim(ABC):
    '''
    Base class to handle wind farm simulation. To be inherited by classes for 
    each specific simulation tool, to handle the specifics of each simulator
    '''

    def __init__(
            self,
            neutral_positions:np.ndarray=None,
            farm_model:str='FLORIS',
            moor_model:str='MoorPy',
            sim_config:str=None,
            wind_speed:float=None,
            wind_direction:float=None,
    ):
        
        # simulator information
        self.sim_steps = 0

        # mooring
        self.sim_config = self._read_config(sim_config)
        self.faero_x = None
        self.faero_y = None
        if moor_model.lower() in AVAILABLE_MOORING_MODELS:
            self.moor_model = moor_model.lower()
        else:
            warnings.warn(
                'mooring model not recognized, defaulting to fixed-bottom'
            )
            self.moor_model = None

        # wind farm
        self.applied_yaws = None
        assert farm_model.lower() in AVAILABLE_FARM_MODELS, \
            f'{farm_model} is not a recognized farm model'
        self.farm_model = farm_model.lower()

        # layout information
        self.neutral_positions = neutral_positions
        self.n_turbines = neutral_positions.shape[1]
        self.repositioned_layout = np.copy(neutral_positions)

        # wind information
        self.wind_speed = wind_speed
        self.wind_direction = wind_direction

    def _read_config(self, config_path):
        '''
        helper to read configs from YAML file for simulation setup
        
        :param config_path: path to YAML containing extra simulation  parameters
        '''
        try:
            with open(config_path, 'r') as f:
                cfg = yaml.safe_load(f)
                return cfg
        except FileNotFoundError:
            print(f'no config file found at {config_path}')
        except yaml.YAMLError as e:
            print(f'error parsing config file:\n{e}')

    # abstract methods to be defined in sim-specific classes
    @abstractmethod
    def make_observation(self):
        '''Observe the simulation environment state'''
        pass

    
    @abstractmethod
    def take_step(self, action):
        '''advance the simulation environment with the given action'''
        pass

    @abstractmethod
    def reset_simulator(self, reset_options):
        '''reset simulation environment'''
        pass

    @abstractmethod
    def get_aero_forces(self):
        '''get the farm coordinate x & y components of the aerodynamic forces'''
        pass

    @abstractmethod
    def solve_repositioning(self):
        '''convert Faero forces to repositioned layout'''
        pass

    @abstractmethod
    def get_powers(self):
        '''get the turbine-level powers across the wind farm'''
        pass

class FlorisFOWFSim(FOWFSim):
    '''
    interface for FLORIS-based steady state simulations
    '''
    def __init__(
            self,
            neutral_positions:np.ndarray=None,
            farm_model:str='FLORIS',
            moor_model:str='MoorPy',
            sim_config:str=None,
            fmodel:FlorisModel=None,
            wind_speed:float=None,
            wind_direction:float=None,
            moor_table_path:str=None,
            fast_relayout:bool=False,
            moor_interp:str='cubic',
    ):
        '''
        :param neutral_positions: numpy array of turbine neutral layout (2, N)
        :type neutral_positions: np.ndarray
        :param farm_model: name of farm simulator model to be used
        :type farm_model: str
        :param moor_model: name of mooring system model ('moorpy' or 'lookup')
        :type moor_model: str
        :param sim_config: path to YAML containing extra simulation  parameters
        :type sim_config: str
        :param fmodel: FLORIS simulator
        :type fmodel: FlorisModel
        :param moor_table_path: mooring lookup table (moor_model='lookup'),
            defaults to the packaged NREL 5MW table
        :type moor_table_path: str
        :param fast_relayout: rebuild only the layout-dependent parts of FLORIS
            when moving turbines (uses private FLORIS internals; default off)
        :type fast_relayout: bool
        :param moor_interp: lookup table interpolation (moor_model='lookup'),
            'cubic' (default, smooth) or 'linear' (bilinear)
        :type moor_interp: str
        '''
        super().__init__(
            neutral_positions,
            farm_model,
            moor_model,
            sim_config,
            wind_speed,
            wind_direction
        )

        # set FLORIS info
        assert farm_model.lower() == 'floris', \
            'farm model does not match simulation interface'
        self.fmodel = fmodel
        self.hub_heights = self.fmodel.core.farm.hub_heights
        self.rotor_diameters = self.fmodel.core.farm.rotor_diameters

        # set fixed wind parameters
        self.air_density = self.fmodel.core.flow_field.air_density

        # set available turbines (init as all active)
        self.available_turbines = np.ones(self.n_turbines, dtype=bool)

        # set mooring model (_init_moor reads moor_interp from self, so
        # subclasses overriding it keep their signature)
        self.moor_interp = moor_interp
        self.ms = self._init_moor(moor_model, moor_table_path)

        # repositioning solver settings (see DEFAULT_SOLVER_OPTIONS) and the
        # (converged, residual_norm, iterations) of the last solve
        self.solver_options = dict(DEFAULT_SOLVER_OPTIONS)
        self.last_solve = None

        # opt-in partial FLORIS rebuild on relayout (see _set_layout_and_yaws)
        self.fast_relayout = fast_relayout

        # warm-start state: last converged repositioned layout
        self.warm_layout = None
        self.net_yaws = None

    def _init_moor(
                self,
                moor_model:str=None,
                moor_table_path:str=None,
    ):
        '''
        helper to instantiate the appropriate mooring model
        '''
        moor_options = self.sim_config['mooring_options']
        match (moor_model or '').lower():
            case 'moorpy':
                ms = MoorPyMooring(moor_options)
                ms.warm_start = True
                return ms
            case 'lookup':
                return LookupMooring(
                    moor_table_path or DEFAULT_MOORING_TABLE,
                    expected_options=moor_options,
                    method=getattr(self, 'moor_interp', 'cubic'),
                )
            case _:
                return None

    def make_observation(self):
        '''
        observes FLORIS-based states
        
        :return observation: observation of physically meaningful state values
        '''
        # get necessary FLORIS outputs
        turbine_wind_speeds = self.fmodel.turbine_average_velocities[0]
        repositioned_layout = self.fmodel.get_turbine_layout()
        repositioned_layout_x, repositioned_layout_y = repositioned_layout
        wind_speed = self.fmodel.core.flow_field.wind_speeds[0]
        wind_direction = self.fmodel.core.flow_field.wind_directions[0]

        # combine for physical parameter stat observation
        obs = np.concatenate((
            [wind_speed],
            [wind_direction],
            turbine_wind_speeds,
            repositioned_layout_x,
            repositioned_layout_y
        ))

        return obs
    
    def take_step(
            self,
            action,
            reset=False,
            warm_start=True,
            initial_layout=None
    ):
        '''
        runs the simulation once, requiring a full vector of yaws
        
        :param action: vector of yaws for each turbine in the wind farm
        :type action: np.ndarray
        :param reset: whether this is a reset run or not (for wake-less power)
        :type reset: bool
        :param warm_start: whether to warm-start from the last converged layout
        :type warm_start: bool
        :param initial_layout: explicit initial layout guess, overrides warm-start
        :type initial_layout: np.ndarray
        '''
        self.applied_yaws = action

        if initial_layout is None and warm_start and self.warm_layout is not None:
            initial_layout = self.warm_layout

        # the solve leaves FLORIS run at the returned layout and net yaws, so no
        # further set() / run() is needed afterwards
        converged, residual, i = self.solve_repositioning(
            initial_layout=initial_layout, **self.solver_options
        )
        self.last_solve = (converged, residual, i)
        if not converged:
            warnings.warn(
                f'repositioning solve did not converge: {residual:0.6f}',
                UserWarning
            )

        if reset: # compute wake-less power, then restore the waked solution
            self.fmodel.run_no_wake()
            self.greedy_no_wake_power = self.fmodel.get_farm_power().item()
            self.fmodel.run()

        self.sim_steps += 1
        self.warm_layout = self.repositioned_layout.copy()

    def reset_simulator(
            self,
            available_turbines=None,
            wind_direction=270,
            wind_speed=11.0
    ):
        '''
        reset simulator to align with values that parameterize current MDP
        
        :param available_turbines: indices of available turbines
        :param wind_direction: freestream wind direction for current episode 
        :param wind_speed: freestream speed for current episode
        '''
    
        # reset steps, layout, and yaw information
        self.sim_steps = 0
        self.warm_layout = None
        self.applied_yaws = None
        self.net_yaws = None
        if self.ms is not None:
            self.ms.reset()

        # reset layout and wind condition (one FLORIS rebuild)
        layout_x, layout_y = self.neutral_positions
        self.wind_speed = wind_speed
        self.wind_direction = wind_direction
        self.fmodel.set(
            layout_x=layout_x,
            layout_y=layout_y,
            wind_speeds=[self.wind_speed],
            wind_directions=[self.wind_direction]
        )

        # reset operable turbine subset
        if available_turbines is not None:
            self.available_turbines = available_turbines

        self.fmodel.reset_operation()
        self.fmodel.set_operation_model('mixed')
        self.fmodel.set(disable_turbines=[~self.available_turbines])

        # run simulation with greedy policy
        self.take_step(action=np.zeros(self.n_turbines), reset=True)

        # clear stored forces
        self.faero_x, self.faero_y = None, None        

    def get_aero_forces(self):
        '''
        compute the aerodynamic forces acting through each turbines rotor
        '''
        # compute magnitude of aerodynamic thrust (drag) force
        ws = self.fmodel.turbine_average_velocities
        Cts = self.fmodel.get_turbine_thrust_coefficients()
        areas = 0.25 * np.pi * self.rotor_diameters**2
        density = self.air_density
        faero = 0.5 * density * areas * Cts * ws**2

        # decompose into turbine x & y components
        wd = self.fmodel.core.flow_field.wind_directions.flatten()
        yaws = self.fmodel.core.farm.yaw_angles
        alpha = np.deg2rad(270 - wd + yaws)
        faero_x, faero_y = np.cos(alpha)*faero, np.sin(alpha)*faero

        self.faero_x = faero_x.squeeze()
        self.faero_y = faero_y.squeeze()
        faero = np.column_stack((self.faero_x, self.faero_y))
        if np.isnan(faero).any():
            raise ValueError('nan values in aerodynamic forces')
        return faero

    def solve_repositioning(
            self,
            max_iter:int=20,
            tol:float=1e-1,
            initial_layout=None,
            method:str='anderson',
            m:int=3,
            beta:float=1.0,
            alpha:float=0.5,
    ):
        '''
        solve the coupled wake / mooring fixed point x = G(x) for the steady
        state repositioned layout, where x is the flattened (2N) layout and
        G(x) = neutral + mooring(F_aero(FLORIS(x, yaws))).

        Each pass costs one FLORIS set() + run() at the current iterate x_k.
        The solve stops when ||G(x_k) - x_k|| <= tol and keeps x_k, so FLORIS is
        left run at the returned layout and net yaws.

        :param max_iter: maximum number of FLORIS evaluations
        :type max_iter: int
        :param tol: convergence tolerance [m] on ||G(x) - x||
        :type tol: float
        :param initial_layout: initial guess for the layout (warm start)
        :type initial_layout: np.ndarray
        :param method: 'anderson' (Anderson acceleration, type II) or
            'relaxation' (fixed relaxation x <- x + alpha * (G(x) - x))
        :type method: str
        :param m: Anderson memory (number of past residual differences)
        :type m: int
        :param beta: Anderson mixing parameter (1 -> undamped)
        :type beta: float
        :param alpha: relaxation factor for method='relaxation'
        :type alpha: float
        :return: (converged, residual_norm, iterations)
        '''
        method = method.lower()
        if method not in ('anderson', 'relaxation'):
            raise ValueError(f'unknown repositioning method: {method!r}')

        neutral = np.asarray(self.neutral_positions, dtype=float)
        start = neutral if initial_layout is None else initial_layout
        x = np.array(start, dtype=float).reshape(-1)
        g_neutral = neutral.reshape(-1)

        if self.applied_yaws is None:
            commanded = np.zeros(self.n_turbines)
        else:
            commanded = np.asarray(self.applied_yaws, dtype=float).reshape(-1)
        net_yaws = commanded[None, :] # platform yaw unknown on the first pass

        g_hist, r_hist = [], []
        prev_res = None
        res_norm = np.inf
        converged = False
        iteration = 0

        while iteration < max_iter:
            # evaluate G at the current iterate
            layout = x.reshape(2, -1)
            self._set_layout_and_yaws(layout[0], layout[1], net_yaws)
            self.fmodel.run()
            iteration += 1
            self.repositioned_layout = layout.copy()
            self.net_yaws = net_yaws

            faero = self.get_aero_forces()
            repos_xys, ptfm_yaws = self.ms.solve(faero)
            g = g_neutral + np.asarray(repos_xys, dtype=float).reshape(-1)
            r = g - x
            res_norm = float(np.linalg.norm(r))

            if res_norm <= tol:
                converged = True
                break

            net_yaws = commanded[None, :] + np.asarray(ptfm_yaws, dtype=float)

            # next iterate
            if method == 'relaxation':
                x = x + alpha * r
            elif prev_res is not None and res_norm > 1.5 * prev_res:
                # safeguard: residual grew, restart history with a damped step
                g_hist, r_hist = [g], [r]
                x = x + 0.5 * r
            else:
                g_hist.append(g)
                r_hist.append(r)
                if len(r_hist) > m + 1:
                    g_hist.pop(0)
                    r_hist.pop(0)
                if len(r_hist) == 1: # plain Picard step
                    x = x + beta * r
                else:
                    dR = np.diff(np.column_stack(r_hist), axis=1)
                    dG = np.diff(np.column_stack(g_hist), axis=1)
                    gamma = np.linalg.lstsq(dR, r, rcond=None)[0]
                    dX = dG - dR
                    x = x + beta * r - (dX + beta * dR) @ gamma
            prev_res = res_norm

        return converged, res_norm, iteration

    def _set_layout_and_yaws(self, layout_x, layout_y, yaw_angles):
        '''
        move the turbines and set the yaws in FLORIS before a run().

        FlorisModel.set() rebuilds the whole FLORIS Core from a dict on every
        call. With `self.fast_relayout` True, only the layout-dependent parts
        (turbine coordinates, rotor grid, sorted per-turbine properties) are
        rebuilt, mirroring floris.core.Core.__attrs_post_init__. This relies on
        private FLORIS internals (checked against FLORIS 4.6-4.7) and falls
        back to set() when the model setup is not the supported one.
        '''
        fmodel = self.fmodel
        core = fmodel.core
        if not (
            self.fast_relayout
            and core.solver['type'] == 'turbine_grid'
            and fmodel._wind_data is None
            and len(layout_x) == core.farm.n_turbines
        ):
            fmodel.set(layout_x=layout_x, layout_y=layout_y, yaw_angles=yaw_angles)
            return

        farm = core.farm
        n_findex = core.flow_field.n_findex
        farm.layout_x = np.asarray(layout_x, dtype=float)
        farm.layout_y = np.asarray(layout_y, dtype=float)

        # run() leaves these per-turbine arrays expanded to (n_findex, N);
        # restore the 1-D definitions a fresh Core starts from
        farm.construct_hub_heights()
        farm.construct_rotor_diameters()
        farm.construct_turbine_TSRs()
        farm.construct_turbine_ref_tilts()
        farm.construct_turbine_correct_cp_ct_for_tilt()
        farm.set_tilt_to_ref_tilt(n_findex)

        core.grid = TurbineGrid(
            turbine_coordinates=farm.coordinates,
            turbine_diameters=farm.rotor_diameters,
            wind_directions=core.flow_field.wind_directions,
            grid_resolution=core.solver['turbine_grid_points'],
        )
        farm.expand_farm_properties(n_findex, core.grid.sorted_coord_indices)

        farm.set_yaw_angles(np.asarray(yaw_angles, dtype=float))
        core.state = State.UNINITIALIZED

    def get_powers(self):
        return self.fmodel.get_turbine_powers().squeeze()
    
    def get_wake_snapshot(
            self,
            title:str='',
            turbine_names:list=None,
            yaw_angles:np.ndarray=None,
            ax=None,
            show=False
    ):
        '''
        use FLORIS visualization tools to make a snapshot of the waked flow

        :param title: figure title
        :type title: str
        :param turbine_names: list of names to identify turbines in the farm
        :type turbine_names: list
        :param yaw_angles: turbine nacelle yaw misalignments 
        :type yaw_angles: np.ndarray
        :param ax: axis to add plot to
        :type ax: matplotlib.axes.Axes
        :param show: whether or not to show the figure
        :type show: bool
        '''
        if turbine_names is None:
            turbine_names = [f'WT-{i}' for i in range(self.n_turbines)]

        if ax is None:
            fig, ax = plt.subplots(dpi=120, figsize=(8,5), layout='constrained')
            ax.set_axis_off()

        horizontal_plane = self.fmodel.calculate_horizontal_plane(
            x_resolution=200,
            y_resolution=200,
            height=self.fmodel.core.farm.hub_heights.squeeze()[0]
        )

        flowviz.visualize_cut_plane(
            horizontal_plane,
            ax=ax,
            label_contours=True,
            title=title
        )

        layoutviz.plot_turbine_rotors(
            self.fmodel, ax=ax, yaw_angles=yaw_angles
        )

        layoutviz.plot_turbine_labels(
            self.fmodel, ax=ax, turbine_names=turbine_names
        )

        if show:
            plt.show()

'''
=============================================================================
                        Mooring system interfaces
=============================================================================
'''

class MoorPyMooring():
    '''
    initializes and wraps a MoorPy object, heavily following the example:
    https://github.com/NREL/MoorPy/blob/master/examples/manual_system.py
    '''
    
    def __init__(
            self,
            options:dict=None
    ):
        '''
        Docstring for __init__
        
        :param options: Parameters needed to set up MoorPy mooring system
        :type options: dict
        '''
        
        # mooring system layout options
        self.depth = options['depth'] # m
        self.anchor_angles = np.deg2rad(options['anchor_angles']) # rad
        self.anchor_2_fairlead_dist = options['anchor_2_fairlead_dist'] # m
        self.line_length = options['line_length'] # m
        self.fairlead_depth = options['fairlead_depth'] # m
        self.neutral_2_fairlead_dist = options['neutral_2_fairlead_dist'] # m

        # mooring system and platform properties
        self.type_name = options['type_name']
        self.diameter = options['diameter'] # mm
        self.material = options['material']
        self.mass = options['mass'] # kg
        self.displaced_volume = options['displaced_volume'] # m^3
        self.metacentric_radius = options['metacentric_radius'] # m
        self.waterplane_area = options['waterplane_area'] # m^2
        self.moment_arm = options['moment_arm'] # m

        # instantiate MoorPy
        ms = mp.System(depth=self.depth)

        # set MoorPy system parameters
        ms.setLineType(
            dnommm=self.diameter,
            material=self.material,
            name=self.type_name
        )

        # add free body to the system
        ms.addBody(
            mytype=0, # 0 -> free to move
            r6=np.zeros(6),# 6 DOF positional vector
            m=self.mass,
            v=self.displaced_volume,
            rM=self.metacentric_radius,
            AWP=self.waterplane_area
        )

        # loop through lines to set anchor, fairlead, and line
        for i, angle in enumerate(self.anchor_angles):
            r_anchor = [
                self.anchor_2_fairlead_dist*np.cos(angle),
                self.anchor_2_fairlead_dist*np.sin(angle),
                -self.depth
            ]

            r_fairlead = [
                self.neutral_2_fairlead_dist*np.cos(angle),
                self.neutral_2_fairlead_dist*np.sin(angle),
                self.fairlead_depth
            ]

            # anchor point for current line
            ms.addPoint(
                mytype=1, # 1 -> fixed point
                r=r_anchor
            )

            # fairlead point for current line
            ms.addPoint(
                mytype=1,
                r=r_fairlead
            )

            # attach fairlead point to the body
            ms.bodyList[0].attachPoint(2*i+2, r_fairlead)

            # connect the line
            ms.addLine(
                lUnstr=self.line_length,
                lineType=self.type_name,
                nSegs=20, # NOTE: may want to play with this for convergence
                pointA=2*i+1,
                pointB=2*i+2
            )

        # set mooring system
        self.ms = ms

        # per-turbine warm start of the equilibrium solves (off by default so
        # that standalone use, e.g. table generation, starts from zero offset)
        self.warm_start = False
        self._r6_last = []

        # init mooring system and test solve
        self.ms.initialize()
        try:
            self.ms.solveEquilibrium3()
        except:
            raise RuntimeError('issue initializing the MoorPy mooring solver')
        
    def solve(
            self,
            forces:np.ndarray
    ):
        '''
        Docstring for solve
        
        :param forces: aerodynamic (x & y) forces acting on each turbines (N, 2)
        :type forces: np.ndarray
        :return positions: turbine movements relative to their neutral positions
        :type positions: np.ndarray

        With `self.warm_start` True, each turbine's equilibrium solve starts
        from that turbine's last solved platform state instead of zero offset.
        '''
        forces = np.asarray(forces, dtype=float)
        use_warm = self.warm_start and len(self._r6_last) == len(forces)
        if not use_warm:
            self._r6_last = [None] * len(forces)

        repos_xy = []
        ptfm_yaws = []
        for k, (fx, fy) in enumerate(forces):
            self.reset_body()
            if np.linalg.norm((fx, fy)) < 1e1: # dont resolve for small force
                repos_xy.append(np.zeros(2))
                ptfm_yaws.append(0)
            else:
                if use_warm and self._r6_last[k] is not None:
                    self.ms.bodyList[0].r6[:] = self._r6_last[k]
                self.ms.bodyList[0].f6Ext = np.array([
                    fx, fy, 0, 0, fx*self.moment_arm, 0
                ])
                self.ms.solveEquilibrium3()
                r6 = np.array(self.ms.bodyList[0].r6, dtype=float)
                self._r6_last[k] = r6
                repos_xy.append(r6[[0, 1]])
                ptfm_yaws.append(np.rad2deg(r6[3]))

        # NOTE: Currently do not solve for z-direction movement and platform
        #       yaw contribution assumed to be negligible (returned as 0). Could
        #       add platform yaws by adjusting angle to be relative to wind dir.
        return np.array(repos_xy).T, np.array(0)

    def reset_body(self):
        '''put the platform back at zero offset with no external load'''
        self.ms.bodyList[0].r6[:] = 0.0
        self.ms.bodyList[0].f6Ext = np.zeros(6)

    def reset(self):
        '''reset the platform and forget the warm-start states'''
        self.reset_body()
        self._r6_last = []


class LookupMooring():
    '''
    quasi-static mooring surrogate: interpolates a precomputed MoorPy table
    mapping the aerodynamic force (fx, fy) [N] on one FOWT to its platform
    displacement (dx, dy) [m] (generated by `python -m fowfsim.mooring_table`).
    The table is interpolated bicubically by default (C2, so finite-difference
    gradients are smooth); method='linear' restores the bilinear interpolation.
    '''

    def __init__(
            self,
            table_path=DEFAULT_MOORING_TABLE,
            expected_options:dict=None,
            method:str='cubic',
    ):
        '''
        :param table_path: path to the .npz lookup table
        :param expected_options: mooring_options the simulation is configured
            with; a warning is issued if the table was built with others
        :param method: table interpolation, 'cubic' (default) or 'linear'
        '''
        data = np.load(table_path)
        self.table_path = Path(table_path)
        self.method = method
        self.fx = np.asarray(data['fx'], dtype=float)
        self.fy = np.asarray(data['fy'], dtype=float)
        self._interp_dx = make_table_interpolator(
            self.fx, self.fy, data['dx'], method
        )
        self._interp_dy = make_table_interpolator(
            self.fx, self.fy, data['dy'], method
        )
        self._warned = False

        if expected_options is not None and 'mooring_options' in data:
            stored = json.loads(str(data['mooring_options']))
            expected = json.loads(json.dumps(expected_options))
            if stored != expected:
                warnings.warn(
                    f'mooring lookup table {self.table_path.name} was built with '
                    'different mooring_options than the simulation config; '
                    'regenerate it with `python -m fowfsim.mooring_table`',
                    UserWarning,
                )

    def reset(self):
        pass

    def solve(self, forces):
        '''
        :param forces: aerodynamic (x & y) forces on each turbine (N, 2)
        :return: displacements (2, N) and platform yaws (0)
        '''
        forces = np.asarray(forces, dtype=float)
        fx = forces[:, 0]
        fy = forces[:, 1]

        fx_clipped = np.clip(fx, self.fx[0], self.fx[-1])
        fy_clipped = np.clip(fy, self.fy[0], self.fy[-1])

        out_of_range = (
            np.any(fx < self.fx[0])
            or np.any(fx > self.fx[-1])
            or np.any(fy < self.fy[0])
            or np.any(fy > self.fy[-1])
        )
        if out_of_range and not self._warned:
            warnings.warn(
                'Mooring lookup table force out of range; clipping to bounds.',
                UserWarning,
            )
            self._warned = True

        points = np.column_stack([fx_clipped, fy_clipped])
        dx = np.asarray(self._interp_dx(points), dtype=float)
        dy = np.asarray(self._interp_dy(points), dtype=float)

        small = np.hypot(fx, fy) < 1e1
        dx[small] = 0.0
        dy[small] = 0.0

        return np.vstack([dx, dy]), np.array(0)