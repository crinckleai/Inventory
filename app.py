"""
================================================================================
INVENTORY STRATEGY SANDBOX — Digital Twin for Inventory Policy Backtesting
================================================================================
Author: Built for supply chain professionals who need to stress-test inventory
        policies against real-world disruption scenarios before committing capital.

Architecture:
    1. DataMapper     — Fuzzy-matches user CSV/Excel columns to required fields
    2. SyntheticData  — Generates realistic multi-SKU demand patterns for testing
    3. PolicyEngine   — Implements 4 inventory policies with full daily simulation
    4. ScenarioEngine — Injects What-If disruptions (lead time, demand, supply)
    5. KPIScorecard   — Calculates service level, turns, holding cost, stockouts
    6. StreamlitApp   — Multi-tab UI with interactive Plotly charts

Mathematical Policies Implemented:
    • Safety Stock (Statistical):  SS = Z × σ_demand × √LT
    • Min-Max:                     Reorder when OH ≤ Min, order up to Max
    • DDMRP:                       3-color buffer (Red/Yellow/Green) with Net Flow
    • Fixed Order Period:          Every X days, order up to target level

DDMRP Implementation Notes (done properly, not the watered-down version):
    - ADU  = Average Daily Usage over a configurable horizon (default 30 days)
    - LTF  = Lead Time Factor = ADU × Decoupled Lead Time
    - VF   = Variability Factor = LTF × Variability % (based on demand CV)
    - Red Zone  = LTF + VF  (safety buffer)
    - Yellow Zone = ADU × Lead Time (cycle stock equivalent)
    - Green Zone  = max(MOQ, ADU × Order Cycle)
    - Top of Green (TOG) = Red + Yellow + Green
    - Net Flow Position = On-Hand + On-Order - Qualified Demand
    - Order triggered when NFP ≤ Top of Yellow (Red + Yellow)
    - Order Qty = TOG - NFP
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from io import BytesIO
from dataclasses import dataclass, field
from typing import Optional
import datetime
import re


# ==============================================================================
# 1. DATA MAPPING — Fuzzy-match user columns to required schema
# ==============================================================================

class DataMapper:
    """
    Maps user-uploaded column names to the internal schema using keyword matching.
    
    Required internal fields:
        date       — Transaction/observation date
        sku        — Product identifier
        demand     — Units consumed/sold/shipped
        lead_time  — Supplier lead time in days
        unit_cost  — Cost per unit for holding cost calculations
        on_hand    — Starting on-hand inventory (optional, used for initial state)
    """

    # Keyword lists for fuzzy matching — ordered by specificity
    FIELD_KEYWORDS = {
        'date': ['date', 'day', 'period', 'time', 'timestamp', 'dt', 'observation'],
        'sku': ['sku', 'item', 'product', 'material', 'part', 'code', 'article', 'pn',
                'part_number', 'material_number', 'item_code', 'product_code', 'upc'],
        'demand': ['demand', 'usage', 'consumption', 'sales', 'qty', 'quantity',
                   'shipped', 'sold', 'requirement', 'forecast', 'volume', 'units'],
        'lead_time': ['lead_time', 'leadtime', 'lt', 'lead', 'replenishment',
                      'delivery_time', 'transit', 'supplier_lt'],
        'unit_cost': ['cost', 'price', 'unit_cost', 'unit_price', 'value',
                      'cogs', 'standard_cost', 'std_cost'],
        'on_hand': ['on_hand', 'onhand', 'oh', 'stock', 'inventory', 'balance',
                    'beginning', 'opening', 'current_stock', 'available'],
    }

    @staticmethod
    def normalize(col_name: str) -> str:
        """Lowercase, strip whitespace, replace separators with underscores."""
        return re.sub(r'[\s\-\.]+', '_', col_name.strip().lower())

    @classmethod
    def auto_map(cls, columns: list) -> dict:
        """
        Returns {internal_field: user_column} for each detected match.
        Uses longest-keyword-first matching to prefer specific over generic terms.
        """
        mapping = {}
        used_cols = set()

        for field_name, keywords in cls.FIELD_KEYWORDS.items():
            # Sort keywords longest first — 'lead_time' should match before 'lead'
            sorted_kw = sorted(keywords, key=len, reverse=True)
            for col in columns:
                if col in used_cols:
                    continue
                norm = cls.normalize(col)
                for kw in sorted_kw:
                    if kw in norm:
                        mapping[field_name] = col
                        used_cols.add(col)
                        break
                if field_name in mapping:
                    break

        return mapping

    @staticmethod
    def validate_mapping(df: pd.DataFrame, mapping: dict) -> list:
        """Returns list of validation errors. Empty list = all good."""
        errors = []
        required = ['date', 'demand']  # Minimum viable fields

        for req in required:
            if req not in mapping:
                errors.append(f"Missing required field: '{req}'. Please map it manually.")

        if 'date' in mapping:
            try:
                pd.to_datetime(df[mapping['date']])
            except Exception:
                errors.append(f"Column '{mapping['date']}' cannot be parsed as dates.")

        if 'demand' in mapping:
            col = mapping['demand']
            if not pd.to_numeric(df[col], errors='coerce').notna().any():
                errors.append(f"Column '{col}' has no valid numeric demand values.")

        return errors

    @staticmethod
    def apply_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
        """
        Renames columns per mapping and enforces data types.
        Returns a clean DataFrame ready for simulation.
        """
        reverse = {v: k for k, v in mapping.items()}
        mapped = df.rename(columns=reverse)

        # Parse date
        if 'date' in mapped.columns:
            mapped['date'] = pd.to_datetime(mapped['date'], errors='coerce')
            mapped = mapped.dropna(subset=['date']).sort_values('date')

        # Numeric coercion
        for col in ['demand', 'lead_time', 'unit_cost', 'on_hand']:
            if col in mapped.columns:
                mapped[col] = pd.to_numeric(mapped[col], errors='coerce')

        # Fill defaults for optional fields
        if 'lead_time' not in mapped.columns:
            mapped['lead_time'] = 7  # Default 7-day lead time
        if 'unit_cost' not in mapped.columns:
            mapped['unit_cost'] = 10.0  # Default $10/unit
        if 'on_hand' not in mapped.columns:
            mapped['on_hand'] = 0
        if 'sku' not in mapped.columns:
            mapped['sku'] = 'SKU_001'  # Single-SKU mode

        mapped['demand'] = mapped['demand'].fillna(0).clip(lower=0)
        mapped['lead_time'] = mapped['lead_time'].fillna(7).clip(lower=1).astype(int)
        mapped['unit_cost'] = mapped['unit_cost'].fillna(10.0).clip(lower=0)

        return mapped


# ==============================================================================
# 2. SYNTHETIC DATA GENERATOR — Realistic multi-SKU demand for testing
# ==============================================================================

class SyntheticDataGenerator:
    """
    Generates synthetic demand data with realistic patterns:
    - Base demand with normal variation
    - Weekly seasonality (lower weekends)
    - Optional seasonal trend (e.g., Ramadan/holiday spikes)
    - Multiple SKUs with different demand profiles
    """

    @staticmethod
    def generate(
        n_skus: int = 3,
        n_days: int = 365,
        start_date: str = '2025-01-01',
        seed: int = 42
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        records = []

        # SKU profiles: (name, base_demand, cv, lead_time, unit_cost, seasonal_peak_month)
        profiles = [
            ('SKU_ALPHA', 120, 0.25, 14, 8.50, 12),   # High volume, Dec peak
            ('SKU_BETA', 45, 0.40, 21, 24.00, 6),      # Medium, high variability, Jun peak
            ('SKU_GAMMA', 200, 0.15, 7, 3.20, 3),       # Very high volume, low CV, Mar peak
            ('SKU_DELTA', 30, 0.55, 28, 52.00, 9),      # Low volume, very spiky, Sep peak
            ('SKU_EPSILON', 80, 0.30, 10, 15.00, 1),    # Medium, Jan peak
        ]

        dates = pd.date_range(start=start_date, periods=n_days, freq='D')

        for i in range(min(n_skus, len(profiles))):
            name, base, cv, lt, cost, peak_month = profiles[i]
            sigma = base * cv

            for j, dt in enumerate(dates):
                # Base demand with normal variation
                d = rng.normal(base, sigma)

                # Weekly pattern: weekends ~30% lower
                if dt.weekday() >= 5:
                    d *= 0.7

                # Seasonal pattern: ±30% sinusoidal peaking at peak_month
                month_offset = (dt.month - peak_month) % 12
                seasonal = 1.0 + 0.3 * np.cos(2 * np.pi * month_offset / 12)
                d *= seasonal

                # Occasional zero-demand days (stockout at customer, holiday, etc.)
                if rng.random() < 0.03:
                    d = 0

                d = max(0, round(d))

                records.append({
                    'date': dt,
                    'sku': name,
                    'demand': d,
                    'lead_time': lt + rng.integers(-2, 3),  # ±2 day LT variability
                    'unit_cost': cost,
                    'on_hand': round(base * lt * 1.2)  # Starting OH ≈ 1.2× pipeline stock
                })

        df = pd.DataFrame(records)
        df['lead_time'] = df['lead_time'].clip(lower=1)
        return df


# ==============================================================================
# 3. SCENARIO ENGINE — What-If disruption injection
# ==============================================================================

@dataclass
class Scenario:
    """Container for a single What-If disruption scenario."""
    name: str
    active: bool = False

    # Lead Time Shift
    lt_shift_pct: float = 0.0         # e.g., 0.50 = +50% longer lead times
    lt_shift_start_day: int = 60      # Day index when shift begins
    lt_shift_duration: int = 30       # How many days the shift lasts

    # Demand Surge
    demand_multiplier: float = 1.0    # e.g., 2.0 = double demand
    demand_surge_start_day: int = 90
    demand_surge_duration: int = 14

    # Supply Freeze (port strike, customs hold, etc.)
    supply_freeze: bool = False
    freeze_start_day: int = 120
    freeze_duration: int = 21


class ScenarioEngine:
    """
    Applies scenario modifications to the base data before simulation.
    Modifications are applied in-place on copies of lead_time and demand arrays.
    """

    @staticmethod
    def apply(
        demand: np.ndarray,
        lead_times: np.ndarray,
        scenario: Scenario,
        n_days: int
    ) -> tuple:
        """
        Returns (modified_demand, modified_lead_times, freeze_mask).
        freeze_mask[i] = True means no orders can arrive on day i.
        """
        mod_demand = demand.copy().astype(float)
        mod_lt = lead_times.copy().astype(float)
        freeze_mask = np.zeros(n_days, dtype=bool)

        if not scenario.active:
            return mod_demand, mod_lt.astype(int), freeze_mask

        # Lead Time Shift
        if scenario.lt_shift_pct != 0:
            start = scenario.lt_shift_start_day
            end = min(start + scenario.lt_shift_duration, n_days)
            mod_lt[start:end] = np.ceil(
                mod_lt[start:end] * (1 + scenario.lt_shift_pct)
            )

        # Demand Surge
        if scenario.demand_multiplier != 1.0:
            start = scenario.demand_surge_start_day
            end = min(start + scenario.demand_surge_duration, n_days)
            mod_demand[start:end] = np.round(
                mod_demand[start:end] * scenario.demand_multiplier
            )

        # Supply Freeze
        if scenario.supply_freeze:
            start = scenario.freeze_start_day
            end = min(start + scenario.freeze_duration, n_days)
            freeze_mask[start:end] = True

        mod_lt = np.clip(mod_lt, 1, None).astype(int)
        mod_demand = np.clip(mod_demand, 0, None)

        return mod_demand, mod_lt, freeze_mask


# ==============================================================================
# 4. INVENTORY SIMULATION ENGINE — Daily loop with order tracking
# ==============================================================================

@dataclass
class SimulationResult:
    """Full daily log of the simulation for one SKU under one policy."""
    dates: list
    on_hand: list
    demand: list
    demand_fulfilled: list
    stockout_flag: list          # 1 = stockout day, 0 = no stockout
    orders_placed: list          # Units ordered on this day
    orders_received: list        # Units received on this day
    reorder_point: list          # Policy-specific trigger level
    target_level: list           # Policy-specific target/max level
    holding_cost_daily: list
    lead_times_used: list
    # DDMRP-specific
    red_zone: list = field(default_factory=list)
    yellow_zone: list = field(default_factory=list)
    green_zone: list = field(default_factory=list)
    net_flow_position: list = field(default_factory=list)


class InventorySimulator:
    """
    Core simulation engine. Runs a daily discrete-event loop tracking:
    - On-hand inventory
    - Orders in transit (with lead time offset)
    - Demand fulfillment / stockouts
    - Holding costs
    
    Each policy is a method that returns (should_order: bool, order_qty: int)
    given the current state.
    """

    # ---------- POLICY: Safety Stock (Statistical) ----------
    @staticmethod
    def policy_safety_stock(
        day: int,
        on_hand: float,
        on_order: float,
        demand_history: np.ndarray,
        lead_time: int,
        params: dict
    ) -> tuple:
        """
        Classic statistical safety stock.
        
        SS = Z × σ_demand × √LT
        ROP = (avg_demand × LT) + SS
        EOQ = avg_demand × LT (simplified; user can override)
        
        Reorder when inventory position (OH + OO) ≤ ROP.
        Order quantity = EOQ (or user-specified fixed qty).
        """
        z_score = params.get('z_score', 1.65)  # ~95% service level
        fixed_order_qty = params.get('order_qty', None)
        lookback = min(len(demand_history), params.get('lookback', 30))

        if lookback < 2:
            return False, 0, lead_time * 10, lead_time * 20  # Bootstrap

        recent = demand_history[-lookback:]
        avg_demand = np.mean(recent)
        std_demand = np.std(recent, ddof=1) if len(recent) > 1 else avg_demand * 0.3

        safety_stock = z_score * std_demand * np.sqrt(lead_time)
        rop = (avg_demand * lead_time) + safety_stock
        eoq = fixed_order_qty if fixed_order_qty else max(1, round(avg_demand * lead_time))

        inventory_position = on_hand + on_order

        should_order = inventory_position <= rop
        qty = max(0, round(eoq)) if should_order else 0

        return should_order, qty, round(rop, 1), round(rop + eoq, 1)

    # ---------- POLICY: Min-Max ----------
    @staticmethod
    def policy_min_max(
        day: int,
        on_hand: float,
        on_order: float,
        demand_history: np.ndarray,
        lead_time: int,
        params: dict
    ) -> tuple:
        """
        Simple Min-Max reorder policy.
        
        When inventory position ≤ Min → order up to Max.
        Order qty = Max - (OH + OO).
        """
        min_level = params.get('min_level', 100)
        max_level = params.get('max_level', 500)

        inventory_position = on_hand + on_order
        should_order = inventory_position <= min_level
        qty = max(0, round(max_level - inventory_position)) if should_order else 0

        return should_order, qty, min_level, max_level

    # ---------- POLICY: DDMRP (Demand-Driven MRP) ----------
    @staticmethod
    def policy_ddmrp(
        day: int,
        on_hand: float,
        on_order: float,
        demand_history: np.ndarray,
        lead_time: int,
        params: dict
    ) -> tuple:
        """
        DDMRP — Demand-Driven Material Requirements Planning.
        
        This is the PROPER implementation, not the dumbed-down version.
        
        Buffer Calculation:
            ADU = Average Daily Usage (over configurable horizon)
            LTF = Lead Time Factor = ADU × Decoupled Lead Time (DLT)
            
            Variability Factor:
                CV = σ_demand / μ_demand (coefficient of variation)
                Variability % = min(CV, 0.8)  — capped at 80%
                VF = LTF × Variability %
            
            Red Zone Base = LTF
            Red Zone Safety = VF
            Red Zone = Red Base + Red Safety
            
            Yellow Zone = ADU × DLT  (the "demand during lead time" band)
            
            Green Zone = max(MOQ, ADU × Order Cycle)
            
            Top of Red (TOR) = Red Zone
            Top of Yellow (TOY) = Red + Yellow
            Top of Green (TOG) = Red + Yellow + Green
        
        Net Flow Position:
            NFP = On-Hand + On-Order - Qualified Demand (today's demand as proxy)
        
        Order Logic:
            If NFP ≤ TOY → place order for (TOG - NFP) units
        """
        adu_horizon = params.get('adu_horizon', 30)  # Days for ADU calculation
        order_cycle = params.get('order_cycle', 7)    # Days between preferred orders
        moq = params.get('moq', 1)                    # Minimum order quantity
        dlt = lead_time                                # Decoupled Lead Time

        lookback = min(len(demand_history), adu_horizon)
        if lookback < 2:
            # Bootstrap: use rough estimates
            adu = 50
            cv = 0.3
        else:
            recent = demand_history[-lookback:]
            adu = np.mean(recent)
            std_d = np.std(recent, ddof=1)
            cv = (std_d / adu) if adu > 0 else 0.3

        # Buffer sizing
        ltf = adu * dlt
        variability_pct = min(cv, 0.80)
        vf = ltf * variability_pct

        red_base = ltf
        red_safety = vf
        red_zone = red_base + red_safety

        yellow_zone = adu * dlt

        green_zone = max(moq, adu * order_cycle)

        tor = red_zone
        toy = red_zone + yellow_zone
        tog = red_zone + yellow_zone + green_zone

        # Net Flow Position: OH + OO - today's demand (qualified demand proxy)
        today_demand = demand_history[-1] if len(demand_history) > 0 else 0
        nfp = on_hand + on_order - today_demand

        should_order = nfp <= toy
        qty = max(0, round(tog - nfp)) if should_order else 0
        if qty > 0 and qty < moq:
            qty = moq

        return should_order, qty, round(toy, 1), round(tog, 1)

    # ---------- POLICY: Fixed Order Period ----------
    @staticmethod
    def policy_fixed_period(
        day: int,
        on_hand: float,
        on_order: float,
        demand_history: np.ndarray,
        lead_time: int,
        params: dict
    ) -> tuple:
        """
        Fixed Order Period (Periodic Review) policy.
        
        Every X days, review and order up to target level.
        Target = avg_demand × (review_period + lead_time) + safety_stock
        Order qty = Target - (OH + OO)
        """
        review_period = params.get('review_period', 7)  # Days between reviews
        z_score = params.get('z_score', 1.65)
        lookback = min(len(demand_history), params.get('lookback', 30))

        if lookback < 2:
            avg_demand = 50
            std_demand = 15
        else:
            recent = demand_history[-lookback:]
            avg_demand = np.mean(recent)
            std_demand = np.std(recent, ddof=1)

        ss = z_score * std_demand * np.sqrt(review_period + lead_time)
        target = avg_demand * (review_period + lead_time) + ss

        # Only order on review days
        is_review_day = (day % review_period == 0)
        inventory_position = on_hand + on_order
        qty = max(0, round(target - inventory_position)) if is_review_day else 0

        return is_review_day and qty > 0, qty, round(ss, 1), round(target, 1)

    # ---------- MAIN SIMULATION LOOP ----------
    @classmethod
    def simulate(
        cls,
        dates: np.ndarray,
        demand: np.ndarray,
        lead_times: np.ndarray,
        unit_costs: np.ndarray,
        initial_on_hand: float,
        policy: str,
        policy_params: dict,
        scenario: Scenario,
        holding_cost_pct: float = 0.25  # Annual holding cost as % of unit cost
    ) -> SimulationResult:
        """
        Run a daily discrete-event simulation.
        
        Parameters:
            dates:           Array of datetime objects
            demand:          Daily demand array
            lead_times:      Daily lead time array (can vary)
            unit_costs:      Daily unit cost array
            initial_on_hand: Starting inventory
            policy:          One of 'safety_stock', 'min_max', 'ddmrp', 'fixed_period'
            policy_params:   Dict of policy-specific parameters
            scenario:        Scenario object with disruption settings
            holding_cost_pct: Annual holding cost as fraction of unit value
        """
        n_days = len(dates)

        # Apply scenario modifications
        mod_demand, mod_lt, freeze_mask = ScenarioEngine.apply(
            demand, lead_times, scenario, n_days
        )

        # Select policy function
        policy_fn = {
            'safety_stock': cls.policy_safety_stock,
            'min_max': cls.policy_min_max,
            'ddmrp': cls.policy_ddmrp,
            'fixed_period': cls.policy_fixed_period,
        }[policy]

        # Initialize tracking arrays
        oh = np.zeros(n_days)
        fulfilled = np.zeros(n_days)
        stockout = np.zeros(n_days, dtype=int)
        orders_placed = np.zeros(n_days)
        orders_received = np.zeros(n_days)
        reorder_pts = np.zeros(n_days)
        target_lvls = np.zeros(n_days)
        holding_costs = np.zeros(n_days)
        red_zones = np.zeros(n_days)
        yellow_zones = np.zeros(n_days)
        green_zones = np.zeros(n_days)
        nfp_arr = np.zeros(n_days)

        # Orders in transit: list of (arrival_day, quantity)
        orders_in_transit = []

        # Daily holding cost rate (annual % / 365)
        daily_hold_rate = holding_cost_pct / 365.0

        oh[0] = initial_on_hand
        demand_history = []

        for day in range(n_days):
            # ---- Step 1: Receive orders that have arrived ----
            arrived = 0
            remaining_orders = []
            for (arrival_day, qty) in orders_in_transit:
                if day >= arrival_day and not freeze_mask[day]:
                    arrived += qty
                elif freeze_mask[day] and day >= arrival_day:
                    # Freeze: delay arrival until freeze ends
                    remaining_orders.append((arrival_day + 1, qty))
                else:
                    remaining_orders.append((arrival_day, qty))
            orders_in_transit = remaining_orders
            orders_received[day] = arrived

            # ---- Step 2: Update on-hand with arrivals ----
            if day == 0:
                oh[day] = initial_on_hand + arrived
            else:
                oh[day] = oh[day - 1] + arrived

            # ---- Step 3: Fulfill demand ----
            today_demand = mod_demand[day]
            demand_history.append(today_demand)

            if oh[day] >= today_demand:
                fulfilled[day] = today_demand
                oh[day] -= today_demand
                stockout[day] = 0
            else:
                fulfilled[day] = max(0, oh[day])
                stockout[day] = 1
                oh[day] = 0  # No backorders in this model — lost sales

            # ---- Step 4: Calculate on-order quantity ----
            on_order = sum(qty for (_, qty) in orders_in_transit)

            # ---- Step 5: Run policy decision ----
            lt_today = mod_lt[day]
            demand_arr = np.array(demand_history)

            should_order, qty, rop, target = policy_fn(
                day=day,
                on_hand=oh[day],
                on_order=on_order,
                demand_history=demand_arr,
                lead_time=lt_today,
                params=policy_params
            )

            reorder_pts[day] = rop
            target_lvls[day] = target

            if should_order and qty > 0:
                arrival_day = day + lt_today
                if arrival_day < n_days:
                    orders_in_transit.append((arrival_day, qty))
                orders_placed[day] = qty

            # ---- Step 6: Holding cost ----
            avg_cost = unit_costs[day] if day < len(unit_costs) else unit_costs[-1]
            holding_costs[day] = oh[day] * avg_cost * daily_hold_rate

            # ---- Step 7: DDMRP buffer tracking ----
            if policy == 'ddmrp':
                lookback = min(len(demand_history), policy_params.get('adu_horizon', 30))
                if lookback >= 2:
                    recent = demand_arr[-lookback:]
                    adu = np.mean(recent)
                    cv = (np.std(recent, ddof=1) / adu) if adu > 0 else 0.3
                    ltf = adu * lt_today
                    vf = ltf * min(cv, 0.80)
                    red_zones[day] = ltf + vf
                    yellow_zones[day] = adu * lt_today
                    green_zones[day] = max(
                        policy_params.get('moq', 1),
                        adu * policy_params.get('order_cycle', 7)
                    )
                    nfp_arr[day] = oh[day] + on_order - today_demand

        return SimulationResult(
            dates=list(dates),
            on_hand=list(oh),
            demand=list(mod_demand),
            demand_fulfilled=list(fulfilled),
            stockout_flag=list(stockout),
            orders_placed=list(orders_placed),
            orders_received=list(orders_received),
            reorder_point=list(reorder_pts),
            target_level=list(target_lvls),
            holding_cost_daily=list(holding_costs),
            lead_times_used=list(mod_lt),
            red_zone=list(red_zones),
            yellow_zone=list(yellow_zones),
            green_zone=list(green_zones),
            net_flow_position=list(nfp_arr),
        )


# ==============================================================================
# 5. KPI SCORECARD — Policy performance metrics
# ==============================================================================

class KPIScorecard:
    """
    Calculates inventory management KPIs from simulation results.
    
    Metrics:
        - Fill Rate %:       Σ(fulfilled) / Σ(demand) × 100
        - Avg Inventory ($): mean(on_hand × unit_cost)
        - Inventory Turns:   Σ(demand × unit_cost) / avg_inventory_value
        - Total Stockout Days: count of days where stockout_flag = 1
        - Avg On-Hand Units: mean(on_hand)
        - Total Holding Cost: Σ(daily_holding_cost)
        - Order Frequency:   count of days where orders_placed > 0
    """

    @staticmethod
    def calculate(result: SimulationResult, unit_costs: np.ndarray) -> dict:
        demand = np.array(result.demand)
        fulfilled = np.array(result.demand_fulfilled)
        oh = np.array(result.on_hand)
        stockouts = np.array(result.stockout_flag)
        holding = np.array(result.holding_cost_daily)
        orders = np.array(result.orders_placed)

        total_demand = demand.sum()
        total_fulfilled = fulfilled.sum()

        fill_rate = (total_fulfilled / total_demand * 100) if total_demand > 0 else 100.0

        avg_oh_units = oh.mean()
        avg_unit_cost = unit_costs.mean() if len(unit_costs) > 0 else 10.0
        avg_inventory_value = avg_oh_units * avg_unit_cost

        # Annualized turns
        n_days = len(demand)
        annual_factor = 365.0 / n_days if n_days > 0 else 1.0
        annual_demand_value = total_demand * avg_unit_cost * annual_factor
        inventory_turns = (annual_demand_value / avg_inventory_value) if avg_inventory_value > 0 else 0

        return {
            'Fill Rate (%)': round(fill_rate, 2),
            'Avg Inventory Value ($)': round(avg_inventory_value, 2),
            'Avg On-Hand (units)': round(avg_oh_units, 1),
            'Inventory Turns (annualized)': round(inventory_turns, 2),
            'Total Stockout Days': int(stockouts.sum()),
            'Total Holding Cost ($)': round(holding.sum(), 2),
            'Orders Placed': int((orders > 0).sum()),
            'Avg Order Size': round(orders[orders > 0].mean(), 1) if (orders > 0).any() else 0,
        }


# ==============================================================================
# 6. EXCEL EXPORT — Download simulation logs
# ==============================================================================

def export_to_excel(result: SimulationResult, kpis: dict, policy_name: str) -> BytesIO:
    """Creates a downloadable Excel workbook with simulation logs and KPI summary."""
    output = BytesIO()

    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        # Daily log
        log_df = pd.DataFrame({
            'Date': result.dates,
            'Demand': result.demand,
            'Demand_Fulfilled': result.demand_fulfilled,
            'On_Hand': result.on_hand,
            'Stockout': result.stockout_flag,
            'Orders_Placed': result.orders_placed,
            'Orders_Received': result.orders_received,
            'Reorder_Point': result.reorder_point,
            'Target_Level': result.target_level,
            'Holding_Cost': result.holding_cost_daily,
            'Lead_Time': result.lead_times_used,
        })
        log_df.to_excel(writer, sheet_name='Daily_Log', index=False)

        # KPI summary
        kpi_df = pd.DataFrame([kpis]).T
        kpi_df.columns = [policy_name]
        kpi_df.to_excel(writer, sheet_name='KPI_Summary')

        # DDMRP buffers (if applicable)
        if any(v != 0 for v in result.red_zone):
            buffer_df = pd.DataFrame({
                'Date': result.dates,
                'Red_Zone': result.red_zone,
                'Yellow_Zone': result.yellow_zone,
                'Green_Zone': result.green_zone,
                'Net_Flow_Position': result.net_flow_position,
                'On_Hand': result.on_hand,
            })
            buffer_df.to_excel(writer, sheet_name='DDMRP_Buffers', index=False)

    output.seek(0)
    return output


# ==============================================================================
# 7. PLOTLY CHARTS — Interactive visualization
# ==============================================================================

def create_inventory_chart(
    result: SimulationResult,
    policy_name: str,
    scenario_name: str
) -> go.Figure:
    """
    Creates a multi-layer inventory chart:
    - On-hand inventory line
    - Demand bars
    - Reorder point / target level bands
    - Stockout markers
    - DDMRP buffer zones (if applicable)
    """
    dates = result.dates

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=[
            f'Inventory Level — {policy_name} | Scenario: {scenario_name}',
            'Daily Demand & Fulfillment'
        ]
    )

    # ---- Top panel: Inventory levels ----

    # DDMRP buffer zones (shaded background)
    if policy_name == 'DDMRP' and any(v != 0 for v in result.red_zone):
        red = np.array(result.red_zone)
        yellow = np.array(result.yellow_zone)
        green = np.array(result.green_zone)

        # Green zone band (top)
        fig.add_trace(go.Scatter(
            x=dates, y=red + yellow + green,
            fill=None, mode='lines', line=dict(width=0),
            showlegend=False, hoverinfo='skip',
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=dates, y=red + yellow,
            fill='tonexty', fillcolor='rgba(76, 175, 80, 0.15)',
            mode='lines', line=dict(width=0),
            name='Green Zone', hoverinfo='skip',
        ), row=1, col=1)

        # Yellow zone band (middle)
        fig.add_trace(go.Scatter(
            x=dates, y=red + yellow,
            fill=None, mode='lines', line=dict(width=0),
            showlegend=False, hoverinfo='skip',
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=dates, y=red,
            fill='tonexty', fillcolor='rgba(255, 193, 7, 0.15)',
            mode='lines', line=dict(width=0),
            name='Yellow Zone', hoverinfo='skip',
        ), row=1, col=1)

        # Red zone band (bottom)
        fig.add_trace(go.Scatter(
            x=dates, y=red,
            fill='tozeroy', fillcolor='rgba(244, 67, 54, 0.12)',
            mode='lines', line=dict(width=0),
            name='Red Zone', hoverinfo='skip',
        ), row=1, col=1)

        # Net Flow Position line
        fig.add_trace(go.Scatter(
            x=dates, y=result.net_flow_position,
            mode='lines', name='Net Flow Position',
            line=dict(color='#9C27B0', width=1.5, dash='dot'),
        ), row=1, col=1)

    else:
        # Non-DDMRP: show reorder point and target bands
        fig.add_trace(go.Scatter(
            x=dates, y=result.target_level,
            mode='lines', name='Target / Max Level',
            line=dict(color='#4CAF50', width=1, dash='dash'),
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=dates, y=result.reorder_point,
            mode='lines', name='Reorder Point / Min',
            line=dict(color='#FF9800', width=1, dash='dash'),
        ), row=1, col=1)

    # On-hand inventory
    fig.add_trace(go.Scatter(
        x=dates, y=result.on_hand,
        mode='lines', name='On-Hand Inventory',
        line=dict(color='#1565C0', width=2.5),
        hovertemplate='Date: %{x}<br>On-Hand: %{y:,.0f}<extra></extra>',
    ), row=1, col=1)

    # Stockout markers
    stockout_dates = [dates[i] for i in range(len(dates)) if result.stockout_flag[i]]
    stockout_oh = [0] * len(stockout_dates)
    if stockout_dates:
        fig.add_trace(go.Scatter(
            x=stockout_dates, y=stockout_oh,
            mode='markers', name='Stockout!',
            marker=dict(color='#D32F2F', size=8, symbol='x'),
        ), row=1, col=1)

    # ---- Bottom panel: Demand ----
    fig.add_trace(go.Bar(
        x=dates, y=result.demand,
        name='Demand', marker_color='rgba(33, 150, 243, 0.4)',
        hovertemplate='Date: %{x}<br>Demand: %{y:,.0f}<extra></extra>',
    ), row=2, col=1)

    fig.add_trace(go.Bar(
        x=dates, y=result.demand_fulfilled,
        name='Fulfilled', marker_color='rgba(76, 175, 80, 0.5)',
        hovertemplate='Date: %{x}<br>Fulfilled: %{y:,.0f}<extra></extra>',
    ), row=2, col=1)

    fig.update_layout(
        height=680,
        template='plotly_white',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=60, r=30, t=60, b=30),
        font=dict(family='Segoe UI, Arial', size=12),
    )
    fig.update_yaxes(title_text='Units', row=1, col=1)
    fig.update_yaxes(title_text='Units', row=2, col=1)

    return fig


def create_kpi_comparison_chart(all_kpis: dict) -> go.Figure:
    """Bar chart comparing KPIs across policies."""
    policies = list(all_kpis.keys())
    metrics = ['Fill Rate (%)', 'Inventory Turns (annualized)', 'Total Stockout Days']

    fig = make_subplots(rows=1, cols=3, subplot_titles=metrics)
    colors = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']

    for j, metric in enumerate(metrics):
        values = [all_kpis[p].get(metric, 0) for p in policies]
        fig.add_trace(go.Bar(
            x=policies, y=values,
            marker_color=colors[:len(policies)],
            text=[f'{v:.1f}' for v in values],
            textposition='outside',
            showlegend=False,
        ), row=1, col=j+1)

    fig.update_layout(
        height=350,
        template='plotly_white',
        margin=dict(l=40, r=30, t=50, b=30),
        font=dict(family='Segoe UI, Arial', size=12),
    )
    return fig


# ==============================================================================
# 8. STREAMLIT APPLICATION — Multi-tab UI
# ==============================================================================

def main():
    st.set_page_config(
        page_title='Inventory Strategy Sandbox',
        page_icon='📦',
        layout='wide',
        initial_sidebar_state='expanded'
    )

    # Custom CSS for professional look
    st.markdown("""
    <style>
        .block-container {padding-top: 1.5rem; padding-bottom: 1rem;}
        .stMetric {background: #f8f9fa; border-radius: 8px; padding: 12px; border-left: 4px solid #1565C0;}
        h1 {color: #0D47A1; font-family: 'Segoe UI', Arial;}
        h2, h3 {color: #1565C0;}
        .stTabs [data-baseweb="tab-list"] {gap: 8px;}
        .stTabs [data-baseweb="tab"] {
            background-color: #f0f2f6; border-radius: 6px 6px 0 0;
            padding: 8px 20px; font-weight: 600;
        }
        .stTabs [aria-selected="true"] {background-color: #1565C0; color: white;}
    </style>
    """, unsafe_allow_html=True)

    st.title('📦 Inventory Strategy Sandbox')
    st.caption('Backtest inventory policies against What-If disruption scenarios')

    # ---- Initialize session state ----
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'mapping' not in st.session_state:
        st.session_state.mapping = {}
    if 'mapped_data' not in st.session_state:
        st.session_state.mapped_data = None

    # ---- TABS ----
    tab1, tab2, tab3 = st.tabs([
        '📤 1. Data Upload',
        '⚙️ 2. Scenario & Policy Config',
        '📊 3. Results & Charts'
    ])

    # ==========================================================================
    # TAB 1: DATA UPLOAD & MAPPING
    # ==========================================================================
    with tab1:
        col_upload, col_preview = st.columns([1, 1.5])

        with col_upload:
            st.subheader('Upload Your Data')
            st.markdown("""
            Upload a CSV or Excel file with historical demand data. 
            The mapper will auto-detect your columns — fix any mismatches below.
            """)

            uploaded_file = st.file_uploader(
                'Choose CSV or Excel',
                type=['csv', 'xlsx', 'xls'],
                help='Must contain at minimum: Date and Demand columns'
            )

            st.markdown('---')
            st.subheader('Or Generate Test Data')
            gen_col1, gen_col2 = st.columns(2)
            with gen_col1:
                n_skus = st.selectbox('Number of SKUs', [1, 2, 3, 4, 5], index=2)
            with gen_col2:
                n_days = st.selectbox('History Length (days)', [90, 180, 365, 730], index=2)

            if st.button('🔧 Generate Synthetic Data', use_container_width=True):
                st.session_state.data = SyntheticDataGenerator.generate(
                    n_skus=n_skus, n_days=n_days
                )
                st.session_state.mapping = {
                    'date': 'date', 'sku': 'sku', 'demand': 'demand',
                    'lead_time': 'lead_time', 'unit_cost': 'unit_cost', 'on_hand': 'on_hand'
                }
                st.session_state.mapped_data = st.session_state.data.copy()
                st.success(f'Generated {n_skus} SKUs × {n_days} days of synthetic demand data.')

        # Handle file upload
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)

                st.session_state.data = df
                st.session_state.mapping = DataMapper.auto_map(list(df.columns))
            except Exception as e:
                st.error(f'Error reading file: {e}')

        # Column mapping UI
        if st.session_state.data is not None:
            with col_preview:
                st.subheader('Data Preview')
                st.dataframe(st.session_state.data.head(20), use_container_width=True, height=250)

            st.markdown('---')
            st.subheader('Column Mapping')
            st.markdown('Auto-detected mappings shown below. Override any incorrect matches.')

            df = st.session_state.data
            cols = ['(not mapped)'] + list(df.columns)

            map_cols = st.columns(6)
            fields = ['date', 'sku', 'demand', 'lead_time', 'unit_cost', 'on_hand']
            labels = ['📅 Date', '🏷️ SKU', '📈 Demand', '🕐 Lead Time', '💰 Unit Cost', '📦 On-Hand']

            new_mapping = {}
            for i, (fld, lbl) in enumerate(zip(fields, labels)):
                with map_cols[i]:
                    current = st.session_state.mapping.get(fld, '(not mapped)')
                    idx = cols.index(current) if current in cols else 0
                    selected = st.selectbox(lbl, cols, index=idx, key=f'map_{fld}')
                    if selected != '(not mapped)':
                        new_mapping[fld] = selected

            st.session_state.mapping = new_mapping

            if st.button('✅ Apply Mapping & Validate', use_container_width=True, type='primary'):
                errors = DataMapper.validate_mapping(df, new_mapping)
                if errors:
                    for err in errors:
                        st.error(err)
                else:
                    mapped = DataMapper.apply_mapping(df.copy(), new_mapping)
                    st.session_state.mapped_data = mapped
                    st.success(
                        f'Mapping validated. '
                        f'{mapped["sku"].nunique()} SKU(s), '
                        f'{len(mapped)} records, '
                        f'{mapped["date"].min().date()} to {mapped["date"].max().date()}'
                    )

    # ==========================================================================
    # TAB 2: SCENARIO & POLICY CONFIGURATION
    # ==========================================================================
    with tab2:
        if st.session_state.mapped_data is None:
            st.warning('⬅️ Go to Tab 1 first: upload data or generate synthetic data, then apply the mapping.')
            st.stop()

        data = st.session_state.mapped_data

        # ---- SKU Selection ----
        st.subheader('SKU Selection')
        skus = sorted(data['sku'].unique())
        selected_sku = st.selectbox('Select SKU to simulate', skus)

        sku_data = data[data['sku'] == selected_sku].reset_index(drop=True)
        st.caption(
            f'{len(sku_data)} days | '
            f'Avg demand: {sku_data["demand"].mean():.0f}/day | '
            f'Avg LT: {sku_data["lead_time"].mean():.0f} days | '
            f'Unit cost: ${sku_data["unit_cost"].mean():.2f}'
        )

        st.markdown('---')

        # ---- Sidebar-style columns for config ----
        col_policy, col_scenario = st.columns([1, 1])

        # ---- POLICY CONFIGURATION ----
        with col_policy:
            st.subheader('📋 Inventory Policy')

            policies_to_run = st.multiselect(
                'Select policies to compare',
                ['Safety Stock (Statistical)', 'Min-Max', 'DDMRP', 'Fixed Order Period'],
                default=['Safety Stock (Statistical)']
            )

            policy_map = {
                'Safety Stock (Statistical)': 'safety_stock',
                'Min-Max': 'min_max',
                'DDMRP': 'ddmrp',
                'Fixed Order Period': 'fixed_period',
            }

            # Holding cost
            holding_pct = st.slider(
                'Annual holding cost (% of unit value)',
                min_value=5, max_value=50, value=25, step=5
            ) / 100.0

            # Initial on-hand override
            default_oh = int(sku_data['on_hand'].iloc[0]) if 'on_hand' in sku_data.columns else 500
            initial_oh = st.number_input(
                'Initial On-Hand (units)',
                min_value=0, max_value=100000, value=default_oh, step=50
            )

            # Policy-specific parameters
            all_policy_params = {}

            if 'Safety Stock (Statistical)' in policies_to_run:
                with st.expander('⚙️ Safety Stock Parameters', expanded=True):
                    ss_z = st.slider('Z-score (service level)',
                                     min_value=1.0, max_value=3.0, value=1.65, step=0.05,
                                     help='1.28→90% | 1.65→95% | 2.05→98% | 2.33→99%')
                    ss_qty = st.number_input('Fixed order qty (0 = auto-EOQ)',
                                             min_value=0, max_value=50000, value=0, step=50)
                    all_policy_params['safety_stock'] = {
                        'z_score': ss_z,
                        'order_qty': ss_qty if ss_qty > 0 else None,
                        'lookback': 30,
                    }

            if 'Min-Max' in policies_to_run:
                with st.expander('⚙️ Min-Max Parameters', expanded=True):
                    avg_d = sku_data['demand'].mean()
                    avg_lt = sku_data['lead_time'].mean()
                    default_min = int(avg_d * avg_lt * 1.2)
                    default_max = int(avg_d * avg_lt * 3.0)
                    mm_min = st.number_input('Min (Reorder Point)', value=default_min, step=50)
                    mm_max = st.number_input('Max (Order-Up-To)', value=default_max, step=50)
                    all_policy_params['min_max'] = {
                        'min_level': mm_min,
                        'max_level': mm_max,
                    }

            if 'DDMRP' in policies_to_run:
                with st.expander('⚙️ DDMRP Parameters', expanded=True):
                    ddmrp_adu = st.slider('ADU horizon (days)', 7, 90, 30, 1)
                    ddmrp_oc = st.slider('Order cycle (days)', 1, 30, 7, 1)
                    ddmrp_moq = st.number_input('Minimum Order Qty (MOQ)', value=1, min_value=1, step=10)
                    all_policy_params['ddmrp'] = {
                        'adu_horizon': ddmrp_adu,
                        'order_cycle': ddmrp_oc,
                        'moq': ddmrp_moq,
                    }

            if 'Fixed Order Period' in policies_to_run:
                with st.expander('⚙️ Fixed Period Parameters', expanded=True):
                    fp_period = st.slider('Review period (days)', 1, 30, 7, 1)
                    fp_z = st.slider('Z-score', 1.0, 3.0, 1.65, 0.05,
                                     key='fp_z')
                    all_policy_params['fixed_period'] = {
                        'review_period': fp_period,
                        'z_score': fp_z,
                        'lookback': 30,
                    }

        # ---- SCENARIO CONFIGURATION ----
        with col_scenario:
            st.subheader('⚡ What-If Scenarios')

            scenario = Scenario(name='Custom')

            # Lead Time Shift
            with st.expander('🕐 Lead Time Shift'):
                lt_active = st.checkbox('Enable lead time increase')
                if lt_active:
                    scenario.active = True
                    scenario.lt_shift_pct = st.slider(
                        'Lead time increase (%)', 10, 200, 50, 10,
                        help='e.g., 50% means a 14-day LT becomes 21 days'
                    ) / 100.0
                    scenario.lt_shift_start_day = st.number_input(
                        'Start day', 1, len(sku_data)-1, 60, key='lt_start')
                    scenario.lt_shift_duration = st.number_input(
                        'Duration (days)', 1, 180, 30, key='lt_dur')

            # Demand Surge
            with st.expander('📈 Demand Surge'):
                ds_active = st.checkbox('Enable demand surge')
                if ds_active:
                    scenario.active = True
                    scenario.demand_multiplier = st.slider(
                        'Demand multiplier', 1.2, 5.0, 2.0, 0.1,
                        help='2.0 = double demand (e.g., Black Friday, Ramadan peak)'
                    )
                    scenario.demand_surge_start_day = st.number_input(
                        'Start day', 1, len(sku_data)-1, 90, key='ds_start')
                    scenario.demand_surge_duration = st.number_input(
                        'Duration (days)', 1, 60, 14, key='ds_dur')

            # Supply Freeze
            with st.expander('🚫 Supply Freeze (Port Strike / Customs Hold)'):
                sf_active = st.checkbox('Enable supply freeze')
                if sf_active:
                    scenario.active = True
                    scenario.supply_freeze = True
                    scenario.freeze_start_day = st.number_input(
                        'Start day', 1, len(sku_data)-1, 120, key='sf_start')
                    scenario.freeze_duration = st.number_input(
                        'Duration (days)', 1, 90, 21, key='sf_dur')

            scenario_label = 'Baseline (No Disruptions)'
            if scenario.active:
                parts = []
                if lt_active:
                    parts.append(f'LT+{int(scenario.lt_shift_pct*100)}%')
                if ds_active:
                    parts.append(f'Demand×{scenario.demand_multiplier}')
                if sf_active:
                    parts.append(f'Freeze {scenario.freeze_duration}d')
                scenario_label = ' + '.join(parts)
                scenario.name = scenario_label

            st.info(f'**Active scenario:** {scenario_label}')

        # ---- RUN SIMULATION ----
        st.markdown('---')
        if st.button('🚀 Run Simulation', use_container_width=True, type='primary'):
            if not policies_to_run:
                st.error('Select at least one policy to simulate.')
            else:
                dates = sku_data['date'].values
                demand = sku_data['demand'].values
                lead_times = sku_data['lead_time'].values
                unit_costs = sku_data['unit_cost'].values

                results = {}
                kpis = {}

                progress = st.progress(0, text='Simulating...')
                for idx, policy_label in enumerate(policies_to_run):
                    policy_key = policy_map[policy_label]
                    params = all_policy_params.get(policy_key, {})

                    result = InventorySimulator.simulate(
                        dates=dates,
                        demand=demand,
                        lead_times=lead_times,
                        unit_costs=unit_costs,
                        initial_on_hand=initial_oh,
                        policy=policy_key,
                        policy_params=params,
                        scenario=scenario,
                        holding_cost_pct=holding_pct,
                    )
                    results[policy_label] = result
                    kpis[policy_label] = KPIScorecard.calculate(result, unit_costs)
                    progress.progress(
                        (idx + 1) / len(policies_to_run),
                        text=f'Completed: {policy_label}'
                    )

                st.session_state.results = results
                st.session_state.kpis = kpis
                st.session_state.scenario_label = scenario_label
                st.session_state.unit_costs = unit_costs
                st.session_state.selected_sku_label = selected_sku

                progress.empty()
                st.success('Simulation complete. Go to Tab 3 for results.')

    # ==========================================================================
    # TAB 3: RESULTS & CHARTS
    # ==========================================================================
    with tab3:
        if 'results' not in st.session_state:
            st.warning('⬅️ Run a simulation first in Tab 2.')
            st.stop()

        results = st.session_state.results
        kpis = st.session_state.kpis
        scenario_label = st.session_state.scenario_label
        sku_label = st.session_state.get('selected_sku_label', 'SKU')

        st.subheader(f'Results for {sku_label} — Scenario: {scenario_label}')

        # ---- KPI Scorecard ----
        st.markdown('### KPI Scorecard')

        # Build comparison table
        kpi_df = pd.DataFrame(kpis).T
        kpi_df.index.name = 'Policy'

        # Highlight best values
        st.dataframe(
            kpi_df.style.format({
                'Fill Rate (%)': '{:.2f}%',
                'Avg Inventory Value ($)': '${:,.0f}',
                'Avg On-Hand (units)': '{:,.0f}',
                'Inventory Turns (annualized)': '{:.2f}',
                'Total Stockout Days': '{:,.0f}',
                'Total Holding Cost ($)': '${:,.0f}',
                'Orders Placed': '{:,.0f}',
                'Avg Order Size': '{:,.0f}',
            }).highlight_max(
                subset=['Fill Rate (%)', 'Inventory Turns (annualized)'],
                color='#C8E6C9'
            ).highlight_min(
                subset=['Total Stockout Days', 'Total Holding Cost ($)', 'Avg Inventory Value ($)'],
                color='#C8E6C9'
            ),
            use_container_width=True
        )

        # KPI comparison bar chart
        if len(kpis) > 1:
            st.plotly_chart(
                create_kpi_comparison_chart(kpis),
                use_container_width=True
            )

        st.markdown('---')

        # ---- Inventory Charts per Policy ----
        st.markdown('### Inventory Level Charts')

        for policy_label, result in results.items():
            policy_key_for_chart = 'DDMRP' if 'DDMRP' in policy_label else policy_label
            fig = create_inventory_chart(result, policy_key_for_chart, scenario_label)
            st.plotly_chart(fig, use_container_width=True)

            # Export button for each policy
            excel_data = export_to_excel(result, kpis[policy_label], policy_label)
            st.download_button(
                label=f'📥 Download {policy_label} simulation log (.xlsx)',
                data=excel_data,
                file_name=f'sim_{policy_label.replace(" ", "_")}_{sku_label}.xlsx',
                mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            )

        # ---- Combined overlay chart (all policies on one) ----
        if len(results) > 1:
            st.markdown('### Combined Overlay')
            fig_combo = go.Figure()
            colors = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']

            for idx, (policy_label, result) in enumerate(results.items()):
                fig_combo.add_trace(go.Scatter(
                    x=result.dates, y=result.on_hand,
                    mode='lines', name=policy_label,
                    line=dict(color=colors[idx % len(colors)], width=2),
                ))

            fig_combo.update_layout(
                title='On-Hand Inventory Comparison Across Policies',
                template='plotly_white',
                height=450,
                hovermode='x unified',
                yaxis_title='On-Hand Units',
                legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                font=dict(family='Segoe UI, Arial', size=12),
            )
            st.plotly_chart(fig_combo, use_container_width=True)


if __name__ == '__main__':
    main()
