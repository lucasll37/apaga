# File path: strategy_making/decision_maker_SD_Round_1.py
"""
Enhanced Decision Maker Implementation

This module provides advanced optimization strategies for port operations including:
- Vessel allocation based on container count prioritization  
- AGV allocation with multi-criteria optimization and anti-congestion algorithms
- Yard block allocation with predictive load balancing and container classification
- QC allocation with intelligent load balancing and efficiency tracking

Implements DecisionMaker interface for use as strategy_maker in port simulation.

Author: Santos Dumont Team
Version: 1.0
Date: 2025
"""

from collections import defaultdict, deque
from datetime import datetime, timedelta
from statistics import median
import math
from typing import Optional, List, Dict, Any, Tuple


class DecisionMaker:
    """
    Enhanced port simulation decision maker with advanced optimization algorithms.
    
    Implements intelligent decision-making for vessel berthing, AGV allocation,
    yard block selection, and quay crane assignment using multi-criteria optimization,
    predictive analytics, and adaptive learning mechanisms.
    
    Compatible with DecisionMaker interface used as strategy_maker.
    """
    
    def __init__(self, wsc_port=None, rl=None):
        """
        Initialize the enhanced decision maker with optimization components.
        
        Args:
            wsc_port: Port simulation instance for accessing entities and state
            rl: Reinforcement learning instance (unused in this heuristic implementation)
        """
        self.wsc_port = wsc_port
        self.reinforcing_learning = rl  # Maintained for compatibility, not used
        
        # AGV Optimization Components
        self.agv_utilization_history: Dict[str, List[Dict]] = defaultdict(list)
        self.congestion_zones: Dict[Tuple[int, int], int] = defaultdict(int)
        self.batch_queue: deque = deque()
        self.last_batch_time: datetime = datetime.now()
        
        # Yard Block Optimization Components  
        self.block_utilization_history: Dict[str, List[Dict]] = defaultdict(list)
        self.block_performance_metrics: Dict[str, Dict] = defaultdict(dict)
        self.dwell_time_predictions: Dict[str, float] = defaultdict(float)
        
        # QC Optimization Components
        self.qc_utilization_history: Dict[str, List[Dict]] = defaultdict(list)
        self.qc_efficiency_scores: Dict[str, float] = defaultdict(lambda: 0.5)
        self.berth_performance_metrics: Dict[str, Dict] = defaultdict(dict)
        
        # Configuration Parameters
        self._initialize_optimization_parameters()
    
    def _initialize_optimization_parameters(self) -> None:
        """Initialize optimization parameters for all allocation strategies."""
        
        # AGV Allocation Weights
        self.AGV_DISTANCE_WEIGHT = 0.4
        self.AGV_CONGESTION_WEIGHT = 0.3
        self.AGV_UTILIZATION_WEIGHT = 0.2
        self.AGV_PRIORITY_WEIGHT = 0.1
        
        # AGV Configuration
        self.AGV_CONGESTION_RADIUS = 200.0
        self.AGV_MAX_BATCH_SIZE = 5
        self.AGV_BATCH_INTERVAL = timedelta(seconds=30)
        self.AGV_DISTANCE_THRESHOLD = 1000.0
        
        # Yard Block Allocation Weights
        self.YARD_DISTANCE_WEIGHT = 0.25
        self.YARD_UTILIZATION_WEIGHT = 0.25
        self.YARD_WAIT_TIME_WEIGHT = 0.20
        self.YARD_FUTURE_LOAD_WEIGHT = 0.15
        self.YARD_CONTAINER_TYPE_WEIGHT = 0.15
        
        # Yard Block Configuration
        self.YARD_UTILIZATION_TARGET = 0.75
        self.YARD_CONGESTION_THRESHOLD = 5
        self.YARD_PREDICTION_WINDOW = 3600
        
        # QC Allocation Weights
        self.QC_LOAD_BALANCING_WEIGHT = 0.4
        self.QC_EFFICIENCY_WEIGHT = 0.3
        self.QC_POSITION_WEIGHT = 0.2
        self.QC_CONTAINER_TYPE_WEIGHT = 0.1
        
        # QC Configuration
        self.QC_SWITCH_PENALTY = 0.2
        self.QC_EFFICIENCY_LEARNING_RATE = 0.1

    # ============================================================================
    # VESSEL ALLOCATION - Container Count Optimization
    # ============================================================================
    
    def customized_allocated_berth(self, waiting_vessel_list: List) -> Tuple[Optional[Any], Optional[Any]]:
        """
        Allocate berth using container count prioritization strategy.
        
        Prioritizes vessels with fewer containers to optimize throughput and reduce
        overall waiting times in the system. This greedy approach maximizes the number
        of vessels processed per unit time.
        
        Args:
            waiting_vessel_list: List of vessels waiting for berth allocation
            
        Returns:
            Tuple of (allocated_berth, allocated_vessel) or (None, None) if no allocation possible
        """
        if not self.wsc_port or not waiting_vessel_list:
            return (None, None)
            
        current_idle_berths = self.wsc_port.berth_being_idle.completed_list
        if not current_idle_berths:
            return (None, None)
        
        # Sort vessels by total container count (ascending - smallest first)
        sorted_vessels = sorted(
            waiting_vessel_list,
            key=self._calculate_vessel_container_count
        )
        
        # Allocate first available berth to vessel with minimum containers
        allocated_berth = current_idle_berths[0]
        allocated_vessel = sorted_vessels[0]
        
        return (allocated_berth, allocated_vessel)
    
    def _calculate_vessel_container_count(self, vessel) -> int:
        """
        Calculate total container count for a vessel.
        
        Args:
            vessel: Vessel object to analyze
            
        Returns:
            Total number of containers (discharging + loading)
        """
        total_containers = 0
        
        # Add discharging containers
        if hasattr(vessel, 'discharging_containers_information') and vessel.discharging_containers_information:
            total_containers += sum(vessel.discharging_containers_information.values())
        
        # Add loading containers  
        if hasattr(vessel, 'loading_containers_information') and vessel.loading_containers_information:
            total_containers += sum(vessel.loading_containers_information.values())
            
        return total_containers

    # ============================================================================
    # AGV ALLOCATION - Multi-Criteria Optimization with Anti-Congestion
    # ============================================================================
    
    def customized_allocated_agvs(self, container) -> Optional[Any]:
        """
        Allocate AGV using advanced multi-criteria optimization.
        
        Implements intelligent AGV selection considering distance, congestion avoidance,
        load balancing, container priority, and task batching. Prevents AGV clustering
        and optimizes overall system throughput.
        
        Args:
            container: Container requiring AGV transportation
            
        Returns:
            Selected AGV or None if no AGV available
        """
        if not self.wsc_port:
            return None
            
        current_idle_agvs = self.wsc_port.agv_being_idle.completed_list
        if not current_idle_agvs:
            return None
        
        # Strategy 1: Intelligent batching for route optimization
        if self._should_batch_agv_containers():
            return self._process_agv_batch_allocation(container, current_idle_agvs)
        
        # Strategy 2: Multi-criteria selection for individual containers
        return self._select_optimal_agv(container, current_idle_agvs)
    
    def _should_batch_agv_containers(self) -> bool:
        """Determine if batching strategy should be applied."""
        time_since_last_batch = datetime.now() - self.last_batch_time
        return (len(self.batch_queue) >= self.AGV_MAX_BATCH_SIZE or 
                time_since_last_batch >= self.AGV_BATCH_INTERVAL)
    
    def _process_agv_batch_allocation(self, container, current_idle_agvs) -> Optional[Any]:
        """Process batch allocation with route optimization."""
        self.batch_queue.append(container)
        
        if len(self.batch_queue) < self.AGV_MAX_BATCH_SIZE:
            return self._select_optimal_agv(container, current_idle_agvs)
        
        # Process complete batch
        batch_containers = list(self.batch_queue)
        self.batch_queue.clear()
        self.last_batch_time = datetime.now()
        
        # Optimize allocations for entire batch (simplified Hungarian algorithm)
        return self._optimize_batch_allocations(batch_containers, current_idle_agvs, container)
    
    def _optimize_batch_allocations(self, containers: List, agvs: List, current_container) -> Optional[Any]:
        """Apply simplified batch optimization algorithm."""
        # Create cost matrix for batch optimization
        allocations = {}
        used_agvs = set()
        
        for container in containers:
            best_agv = None
            min_cost = float('inf')
            
            for agv in agvs:
                if agv not in used_agvs:
                    cost = self._calculate_agv_comprehensive_score(container, agv)
                    if cost < min_cost:
                        min_cost = cost
                        best_agv = agv
            
            if best_agv:
                allocations[id(container)] = best_agv
                used_agvs.add(best_agv)
        
        return allocations.get(id(current_container), self._select_optimal_agv(current_container, agvs))
    
    def _select_optimal_agv(self, container, current_idle_agvs) -> Optional[Any]:
        """Select optimal AGV using multi-criteria scoring."""
        # Update congestion analysis
        self._update_agv_congestion_zones(current_idle_agvs)
        
        best_agv = None
        best_score = float('inf')
        
        for agv in current_idle_agvs:
            score = self._calculate_agv_comprehensive_score(container, agv)
            
            if score < best_score:
                best_score = score
                best_agv = agv
        
        # Record allocation for learning
        if best_agv:
            self._record_agv_utilization(best_agv, container)
        
        return best_agv
    
    def _calculate_agv_comprehensive_score(self, container, agv) -> float:
        """Calculate comprehensive AGV selection score."""
        from port_simulation.entity.agv import AGV
        
        # 1. Distance Score (normalized 0-1)
        distance = AGV.calculate_distance(agv.current_location, container.current_location)
        distance_score = min(distance / 2000.0, 1.0)
        
        # 2. Congestion Score (anti-clustering)
        congestion_score = self._calculate_agv_congestion_score(agv)
        
        # 3. Utilization Score (load balancing)
        utilization_score = self._calculate_agv_utilization_score(agv)
        
        # 4. Priority Score (container urgency)
        priority_score = self._calculate_agv_priority_score(container)
        
        # Weighted combination
        total_score = (
            distance_score * self.AGV_DISTANCE_WEIGHT +
            congestion_score * self.AGV_CONGESTION_WEIGHT +
            utilization_score * self.AGV_UTILIZATION_WEIGHT +
            priority_score * self.AGV_PRIORITY_WEIGHT
        )
        
        return total_score
    
    def _update_agv_congestion_zones(self, current_idle_agvs: List) -> None:
        """Update congestion zone mapping for AGV distribution analysis."""
        self.congestion_zones.clear()
        grid_size = 100  # meters per grid cell
        
        for agv in current_idle_agvs:
            grid_x = int(agv.current_location.x_coordinate // grid_size)
            grid_y = int(agv.current_location.y_coordinate // grid_size)
            self.congestion_zones[(grid_x, grid_y)] += 1
    
    def _calculate_agv_congestion_score(self, agv) -> float:
        """Calculate congestion penalty score for AGV location."""
        from port_simulation.entity.agv import AGV
        
        nearby_agvs = 0
        if self.wsc_port:
            for other_agv in self.wsc_port.agvs:
                if (other_agv != agv and 
                    other_agv in self.wsc_port.agv_being_idle.completed_list):
                    distance = AGV.calculate_distance(agv.current_location, other_agv.current_location)
                    if distance <= self.AGV_CONGESTION_RADIUS:
                        nearby_agvs += 1
        
        return min(nearby_agvs / 10.0, 1.0)  # Normalize to 0-1
    
    def _calculate_agv_utilization_score(self, agv) -> float:
        """Calculate utilization-based score favoring less utilized AGVs."""
        agv_history = self.agv_utilization_history.get(agv.id, [])
        if not agv_history:
            return 0.0  # Favor unused AGVs
        
        recent_usage = agv_history[-10:]  # Last 10 operations
        usage_frequency = len(recent_usage) / 10.0
        return usage_frequency
    
    def _calculate_agv_priority_score(self, container) -> float:
        """Calculate container priority score."""
        priority_score = 0.5  # Default neutral
        
        # Prioritize discharging containers (recently arrived)
        if hasattr(container, 'in_discharging') and container.in_discharging:
            priority_score -= 0.2
        
        # Consider vessel size (smaller vessels = higher priority)
        if hasattr(container, 'loading_vessel_id'):
            priority_score -= 0.1
        
        # Prioritize containers close to active berths
        if hasattr(container, 'current_location') and self.wsc_port:
            min_distance_to_berth = self._get_min_distance_to_active_berth(container)
            if min_distance_to_berth < self.AGV_DISTANCE_THRESHOLD:
                priority_score -= 0.1
        
        return max(0.0, min(1.0, priority_score))
    
    def _get_min_distance_to_active_berth(self, container) -> float:
        """Calculate minimum distance to any active berth."""
        min_distance = float('inf')
        
        for berth in self.wsc_port.berths:
            if hasattr(berth, 'equipped_qcs') and berth.equipped_qcs:
                from port_simulation.entity.agv import AGV
                distance = AGV.calculate_distance(
                    container.current_location, 
                    berth.equipped_qcs[0].cp
                )
                min_distance = min(min_distance, distance)
        
        return min_distance
    
    def _record_agv_utilization(self, agv, container) -> None:
        """Record AGV utilization for historical analysis."""
        utilization_record = {
            'timestamp': datetime.now(),
            'container_id': getattr(container, 'id', 'unknown'),
            'location': (agv.current_location.x_coordinate, agv.current_location.y_coordinate)
        }
        
        self.agv_utilization_history[agv.id].append(utilization_record)
        
        # Maintain recent history only
        if len(self.agv_utilization_history[agv.id]) > 50:
            self.agv_utilization_history[agv.id].pop(0)

    # ============================================================================
    # YARD BLOCK ALLOCATION - Predictive Load Balancing with Container Classification
    # ============================================================================
    
    def customized_determine_yard_block(self, agv) -> Optional[Any]:
        """
        Determine optimal yard block using predictive multi-criteria optimization.
        
        Implements advanced yard block selection considering current utilization,
        predicted future load, YC wait times, container destination classification,
        and distance optimization. Maintains balanced utilization across all blocks.
        
        Args:
            agv: AGV requiring yard block allocation
            
        Returns:
            Selected yard block or None if no block available
        """
        if not self.wsc_port or not self.wsc_port.yard_blocks:
            return None
        
        # Get available blocks with dynamic capacity analysis
        available_blocks = self._get_available_yard_blocks()
        if not available_blocks:
            return None
        
        # Apply advanced multi-criteria selection
        selected_block = self._select_optimal_yard_block(agv, available_blocks)
        
        # Record allocation for predictive learning
        if selected_block:
            self._record_yard_block_allocation(selected_block, agv)
        
        return selected_block
    
    def _get_available_yard_blocks(self) -> List[Any]:
        """Get available yard blocks with dynamic capacity analysis."""
        available_blocks = []
        
        for block in self.wsc_port.yard_blocks:
            # Static capacity check
            static_available = block.capacity > (block.reserved_slots + len(block.stacked_containers))
            
            # Dynamic capacity check with future load prediction
            predicted_load = self._predict_block_future_load(block)
            dynamic_available = (block.capacity * 0.9) > (len(block.stacked_containers) + predicted_load)
            
            if static_available and dynamic_available:
                available_blocks.append(block)
        
        return available_blocks
    
    def _select_optimal_yard_block(self, agv, available_blocks: List[Any]) -> Optional[Any]:
        """Select optimal yard block using comprehensive scoring."""
        best_block = None
        best_score = float('inf')
        
        for block in available_blocks:
            score = self._calculate_yard_block_comprehensive_score(agv, block)
            
            if score < best_score:
                best_score = score
                best_block = block
        
        return best_block
    
    def _calculate_yard_block_comprehensive_score(self, agv, block) -> float:
        """Calculate comprehensive yard block selection score."""
        from port_simulation.entity.agv import AGV
        
        # 1. Distance Score (normalized)
        distance = AGV.calculate_distance(agv.current_location, block.cp)
        distance_score = min(distance / 1500.0, 1.0)
        
        # 2. Utilization Score (target-based optimization)
        utilization_score = self._calculate_yard_utilization_score(block)
        
        # 3. YC Wait Time Score
        wait_time_score = self._calculate_yard_wait_time_score(block)
        
        # 4. Future Load Score (predictive)
        future_load_score = self._calculate_yard_future_load_score(block)
        
        # 5. Container Classification Score
        container_type_score = self._calculate_yard_container_type_score(agv, block)
        
        # Weighted combination
        total_score = (
            distance_score * self.YARD_DISTANCE_WEIGHT +
            utilization_score * self.YARD_UTILIZATION_WEIGHT +
            wait_time_score * self.YARD_WAIT_TIME_WEIGHT +
            future_load_score * self.YARD_FUTURE_LOAD_WEIGHT +
            container_type_score * self.YARD_CONTAINER_TYPE_WEIGHT
        )
        
        return total_score
    
    def _calculate_yard_utilization_score(self, block) -> float:
        """Calculate utilization score based on target optimization."""
        current_utilization = (len(block.stacked_containers) + block.reserved_slots) / block.capacity
        
        # Penalize deviation from target utilization (U-shaped function)
        deviation = abs(current_utilization - self.YARD_UTILIZATION_TARGET)
        utilization_score = deviation * 2.0  # Amplify deviation penalty
        
        return min(utilization_score, 1.0)
    
    def _calculate_yard_wait_time_score(self, block) -> float:
        """Calculate YC wait time score."""
        reserved_slots = block.reserved_slots
        processing_time_per_container = 90  # seconds per container
        estimated_wait_time = reserved_slots * processing_time_per_container
        
        # Normalize wait time (max 10 minutes considered acceptable)
        wait_time_score = min(estimated_wait_time / 600.0, 1.0)
        return wait_time_score
    
    def _calculate_yard_future_load_score(self, block) -> float:
        """Calculate future load prediction score."""
        predicted_load = self._predict_block_future_load(block)
        future_utilization = (len(block.stacked_containers) + predicted_load) / block.capacity
        
        if future_utilization > 0.9:  # Over 90% capacity
            return 1.0  # Maximum penalty
        elif future_utilization < 0.3:  # Under 30% capacity  
            return 0.8  # Underutilization penalty
        else:
            return 0.2  # Optimal range
    
    def _predict_block_future_load(self, block) -> float:
        """Predict future load using historical pattern analysis."""
        block_history = self.block_utilization_history.get(block.id, [])
        
        if len(block_history) < 3:
            return block.reserved_slots * 0.5  # Conservative estimate
        
        # Calculate moving average of recent container additions
        recent_loads = [entry['containers_added'] for entry in block_history[-5:]]
        if recent_loads:
            predicted_load = sum(recent_loads) / len(recent_loads) * 0.3  # 30% of historical average
            return max(0, predicted_load)
        
        return 0
    
    def _calculate_yard_container_type_score(self, agv, block) -> float:
        """Calculate container type classification score for consolidation."""
        if not hasattr(agv, 'loaded_container') or not agv.loaded_container:
            return 0.5  # Neutral if no container information
        
        container = agv.loaded_container
        
        # Implement destination-based consolidation strategy
        if hasattr(container, 'loading_vessel_id'):
            vessel_id = container.loading_vessel_id
            
            # Count containers with same destination in this block
            same_destination_count = sum(
                1 for c in block.stacked_containers 
                if hasattr(c, 'loading_vessel_id') and c.loading_vessel_id == vessel_id
            )
            
            if same_destination_count > 0:
                return 0.0  # Bonus for destination consolidation
            elif len(block.stacked_containers) == 0:
                return 0.2  # Slight bonus for empty blocks
            else:
                return 0.6  # Penalty for destination mixing
        
        return 0.5  # Neutral score
    
    def _record_yard_block_allocation(self, block, agv) -> None:
        """Record yard block allocation for predictive learning."""
        allocation_record = {
            'timestamp': datetime.now(),
            'block_id': block.id,
            'agv_id': agv.id,
            'containers_added': 1,
            'utilization_before': (len(block.stacked_containers) + block.reserved_slots) / block.capacity,
            'estimated_wait_time': block.reserved_slots * 90
        }
        
        self.block_utilization_history[block.id].append(allocation_record)
        
        # Maintain recent history only
        if len(self.block_utilization_history[block.id]) > 100:
            self.block_utilization_history[block.id].pop(0)

    # ============================================================================
    # QC ALLOCATION - Intelligent Load Balancing with Efficiency Tracking
    # ============================================================================
    
    def determine_qc(self, container) -> Optional[Any]:
        """
        Determine optimal QC using intelligent load balancing and efficiency tracking.
        
        Implements adaptive QC selection that switches between round-robin and advanced
        multi-criteria optimization based on current load imbalance. Tracks historical
        efficiency and optimizes for balanced utilization across all QCs.
        
        Args:
            container: Container requiring QC assignment
            
        Returns:
            Selected QC or None if no QC available
        """
        # Find target berth for the container
        target_berth = self._find_container_target_berth(container)
        if not target_berth or not target_berth.equipped_qcs:
            return None
        
        # Select QC using adaptive strategy
        selected_qc = self._select_optimal_qc(container, target_berth)
        
        # Record allocation for efficiency learning
        if selected_qc:
            self._record_qc_allocation(selected_qc, container, target_berth)
        
        return selected_qc
    
    def _find_container_target_berth(self, container) -> Optional[Any]:
        """Find the appropriate berth for container loading."""
        if not self.wsc_port or not hasattr(container, 'loading_vessel_id'):
            return None
        
        # Enhanced berth finding with validation
        for berth in self.wsc_port.berths:
            if (berth.berthed_vessel and 
                berth.berthed_vessel.id == container.loading_vessel_id):
                
                # Additional week validation if available
                if (hasattr(container, 'week') and hasattr(berth.berthed_vessel, 'week') and
                    berth.berthed_vessel.week <= container.week):
                    continue
                
                return berth
        
        return None
    
    def _select_optimal_qc(self, container, berth) -> Optional[Any]:
        """Select optimal QC using adaptive strategy."""
        if not berth.equipped_qcs:
            return None
        
        # Decide between round-robin and advanced selection
        if self._should_use_advanced_qc_selection(berth):
            return self._advanced_qc_selection(container, berth)
        else:
            return self._improved_round_robin_qc_selection(berth)
    
    def _should_use_advanced_qc_selection(self, berth) -> bool:
        """Determine if advanced selection should be used based on load imbalance."""
        qc_loads = [self._get_qc_current_load(qc) for qc in berth.equipped_qcs]
        
        if not qc_loads:
            return False
        
        # Use advanced selection when load variance exceeds threshold
        load_variance = max(qc_loads) - min(qc_loads)
        return load_variance > 3  # More than 3 container difference
    
    def _advanced_qc_selection(self, container, berth) -> Optional[Any]:
        """Advanced QC selection using multi-criteria optimization."""
        best_qc = None
        best_score = float('inf')
        
        for qc in berth.equipped_qcs:
            score = self._calculate_qc_comprehensive_score(container, qc, berth)
            
            if score < best_score:
                best_score = score
                best_qc = qc
        
        return best_qc
    
    def _improved_round_robin_qc_selection(self, berth) -> Any:
        """Improved round-robin selection with proper wraparound."""
        if not hasattr(berth, 'current_work_qc'):
            berth.current_work_qc = 0
        
        # Select current QC
        selected_qc = berth.equipped_qcs[berth.current_work_qc]
        
        # Advance to next QC with wraparound
        berth.current_work_qc = (berth.current_work_qc + 1) % len(berth.equipped_qcs)
        
        return selected_qc
    
    def _calculate_qc_comprehensive_score(self, container, qc, berth) -> float:
        """Calculate comprehensive QC selection score."""
        # 1. Load Balance Score (favor less loaded QCs)
        load_balance_score = self._calculate_qc_load_balance_score(qc, berth)
        
        # 2. Efficiency Score (favor historically efficient QCs)
        efficiency_score = self._calculate_qc_efficiency_score(qc)
        
        # 3. Position Score (favor QCs closer to container)
        position_score = self._calculate_qc_position_score(container, qc)
        
        # 4. Container Type Score (favor specialized QCs if applicable)
        container_type_score = self._calculate_qc_container_type_score(container, qc)
        
        # Weighted combination
        total_score = (
            load_balance_score * self.QC_LOAD_BALANCING_WEIGHT +
            efficiency_score * self.QC_EFFICIENCY_WEIGHT +
            position_score * self.QC_POSITION_WEIGHT +
            container_type_score * self.QC_CONTAINER_TYPE_WEIGHT
        )
        
        return total_score
    
    def _calculate_qc_load_balance_score(self, qc, berth) -> float:
        """Calculate load balancing score for QC."""
        current_load = self._get_qc_current_load(qc)
        
        # Calculate average load across all QCs in berth
        total_load = sum(self._get_qc_current_load(other_qc) for other_qc in berth.equipped_qcs)
        avg_load = total_load / len(berth.equipped_qcs) if berth.equipped_qcs else 0
        
        # Penalize QCs with above-average load
        if current_load > avg_load and avg_load > 0:
            return (current_load - avg_load) / avg_load
        else:
            return 0.0  # Bonus for below-average load
    
    def _calculate_qc_efficiency_score(self, qc) -> float:
        """Calculate efficiency-based score from historical performance."""
        efficiency = self.qc_efficiency_scores.get(qc.id, 0.5)
        
        # Convert efficiency (0-1) to score (lower is better)
        return 1.0 - efficiency
    
    def _calculate_qc_position_score(self, container, qc) -> float:
        """Calculate position-based score considering QC-container proximity."""
        if hasattr(container, 'current_location') and hasattr(qc, 'cp'):
            from port_simulation.entity.agv import AGV
            distance = AGV.calculate_distance(container.current_location, qc.cp)
            return min(distance / 500.0, 1.0)  # Normalize to 500m maximum
        
        return 0.5  # Neutral if no position information
    
    def _calculate_qc_container_type_score(self, container, qc) -> float:
        """Calculate container type specialization score."""
        # Simplified implementation - can be enhanced with actual QC specialization data
        return 0.5  # Neutral for all QCs currently
    
    def _get_qc_current_load(self, qc) -> int:
        """Get current estimated load for a QC based on recent allocations."""
        qc_history = self.qc_utilization_history.get(qc.id, [])
        
        if not qc_history:
            return 0
        
        # Count recent allocations within last 30 minutes
        current_time = datetime.now()
        recent_allocations = [
            entry for entry in qc_history[-10:]
            if (current_time - entry['timestamp']).total_seconds() < 1800
        ]
        
        return len(recent_allocations)
    
    def _record_qc_allocation(self, qc, container, berth) -> None:
        """Record QC allocation for efficiency learning and load tracking."""
        allocation_record = {
            'timestamp': datetime.now(),
            'qc_id': qc.id,
            'berth_id': berth.id,
            'container_id': getattr(container, 'id', 'unknown'),
            'container_type': getattr(container, 'in_discharging', None)
        }
        
        self.qc_utilization_history[qc.id].append(allocation_record)
        
        # Maintain recent history only (last 200 operations)
        if len(self.qc_utilization_history[qc.id]) > 200:
            self.qc_utilization_history[qc.id].pop(0)
    
    def update_qc_efficiency(self, qc_id: str, performance_metric: float) -> None:
        """
        Update QC efficiency score based on performance metrics.
        
        Args:
            qc_id: QC identifier
            performance_metric: Performance score (0.0 to 1.0, higher is better)
        """
        current_efficiency = self.qc_efficiency_scores[qc_id]
        
        # Exponential moving average for smooth learning
        new_efficiency = (self.QC_EFFICIENCY_LEARNING_RATE * performance_metric + 
                         (1 - self.QC_EFFICIENCY_LEARNING_RATE) * current_efficiency)
        
        self.qc_efficiency_scores[qc_id] = max(0.0, min(1.0, new_efficiency))

    # ============================================================================
    # PERFORMANCE MONITORING AND ANALYTICS
    # ============================================================================
    
    def get_system_performance_metrics(self) -> Dict[str, Any]:
        """
        Get comprehensive system performance metrics for monitoring and optimization.
        
        Returns:
            Dictionary containing performance metrics for all subsystems
        """
        return {
            'vessel_allocation': self._get_vessel_allocation_metrics(),
            'agv_allocation': self._get_agv_allocation_metrics(), 
            'yard_block_allocation': self._get_yard_block_metrics(),
            'qc_allocation': self._get_qc_allocation_metrics(),
            'timestamp': datetime.now().isoformat()
        }
    
    def _get_vessel_allocation_metrics(self) -> Dict[str, Any]:
        """Get vessel allocation performance metrics."""
        return {
            'strategy': 'container_count_optimization',
            'description': 'Prioritizes vessels with fewer containers for improved throughput'
        }
    
    def _get_agv_allocation_metrics(self) -> Dict[str, Any]:
        """Get AGV allocation performance metrics."""
        if not self.wsc_port:
            return {}
        
        total_allocations = sum(len(history) for history in self.agv_utilization_history.values())
        active_agvs = len([agv_id for agv_id, history in self.agv_utilization_history.items() if history])
        
        return {
            'total_allocations': total_allocations,
            'active_agvs': active_agvs,
            'batch_queue_size': len(self.batch_queue),
            'congestion_zones_detected': len(self.congestion_zones),
            'avg_utilization_per_agv': total_allocations / max(active_agvs, 1),
            'strategy_weights': {
                'distance': self.AGV_DISTANCE_WEIGHT,
                'congestion': self.AGV_CONGESTION_WEIGHT,
                'utilization': self.AGV_UTILIZATION_WEIGHT,
                'priority': self.AGV_PRIORITY_WEIGHT
            }
        }
    
    def _get_yard_block_metrics(self) -> Dict[str, Any]:
        """Get yard block allocation performance metrics."""
        if not self.wsc_port or not self.wsc_port.yard_blocks:
            return {}
        
        # Calculate utilization statistics
        utilizations = []
        for block in self.wsc_port.yard_blocks:
            if block.capacity > 0:
                utilization = (len(block.stacked_containers) + block.reserved_slots) / block.capacity
                utilizations.append(utilization)
        
        total_capacity = sum(block.capacity for block in self.wsc_port.yard_blocks)
        total_used = sum(len(block.stacked_containers) + block.reserved_slots 
                        for block in self.wsc_port.yard_blocks)
        
        return {
            'total_blocks': len(self.wsc_port.yard_blocks),
            'total_capacity': total_capacity,
            'overall_utilization': total_used / total_capacity if total_capacity > 0 else 0,
            'utilization_statistics': {
                'mean': sum(utilizations) / len(utilizations) if utilizations else 0,
                'min': min(utilizations) if utilizations else 0,
                'max': max(utilizations) if utilizations else 0,
                'target': self.YARD_UTILIZATION_TARGET,
                'std_dev': self._calculate_standard_deviation(utilizations)
            },
            'strategy_weights': {
                'distance': self.YARD_DISTANCE_WEIGHT,
                'utilization': self.YARD_UTILIZATION_WEIGHT,
                'wait_time': self.YARD_WAIT_TIME_WEIGHT,
                'future_load': self.YARD_FUTURE_LOAD_WEIGHT,
                'container_type': self.YARD_CONTAINER_TYPE_WEIGHT
            },
            'predictions_active': len(self.block_utilization_history)
        }
    
    def _get_qc_allocation_metrics(self) -> Dict[str, Any]:
        """Get QC allocation performance metrics."""
        if not self.wsc_port:
            return {}
        
        total_qcs = len(self.wsc_port.qcs) if hasattr(self.wsc_port, 'qcs') else 0
        active_qcs = len([qc_id for qc_id, history in self.qc_utilization_history.items() if history])
        
        efficiency_values = list(self.qc_efficiency_scores.values())
        total_allocations = sum(len(history) for history in self.qc_utilization_history.values())
        
        return {
            'total_qcs': total_qcs,
            'active_qcs': active_qcs,
            'total_allocations': total_allocations,
            'efficiency_statistics': {
                'mean': sum(efficiency_values) / len(efficiency_values) if efficiency_values else 0.5,
                'min': min(efficiency_values) if efficiency_values else 0.5,
                'max': max(efficiency_values) if efficiency_values else 0.5,
                'median': median(efficiency_values) if efficiency_values else 0.5
            },
            'strategy_weights': {
                'load_balancing': self.QC_LOAD_BALANCING_WEIGHT,
                'efficiency': self.QC_EFFICIENCY_WEIGHT,
                'position': self.QC_POSITION_WEIGHT,
                'container_type': self.QC_CONTAINER_TYPE_WEIGHT
            },
            'learning_rate': self.QC_EFFICIENCY_LEARNING_RATE
        }
    
    def _calculate_standard_deviation(self, values: List[float]) -> float:
        """Calculate standard deviation of a list of values."""
        if len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return math.sqrt(variance)
    
    # ============================================================================
    # SYSTEM OPTIMIZATION AND PARAMETER TUNING
    # ============================================================================
    
    def optimize_parameters(self, performance_data: Dict[str, Any]) -> None:
        """
        Optimize system parameters based on performance feedback.
        
        Args:
            performance_data: Dictionary containing system performance metrics
        """
        self._optimize_agv_parameters(performance_data.get('agv_metrics', {}))
        self._optimize_yard_parameters(performance_data.get('yard_metrics', {}))
        self._optimize_qc_parameters(performance_data.get('qc_metrics', {}))
    
    def _optimize_agv_parameters(self, agv_metrics: Dict[str, Any]) -> None:
        """Optimize AGV allocation parameters based on performance."""
        avg_travel_time = agv_metrics.get('avg_travel_time', 0)
        
        if avg_travel_time > 300:  # If average travel time > 5 minutes
            # Increase distance weight to prioritize closer AGVs
            self.AGV_DISTANCE_WEIGHT = min(0.5, self.AGV_DISTANCE_WEIGHT + 0.05)
            self.AGV_CONGESTION_WEIGHT = max(0.2, self.AGV_CONGESTION_WEIGHT - 0.02)
        elif avg_travel_time < 120:  # If average travel time < 2 minutes
            # Increase congestion weight to better distribute AGVs
            self.AGV_CONGESTION_WEIGHT = min(0.4, self.AGV_CONGESTION_WEIGHT + 0.05)
            self.AGV_DISTANCE_WEIGHT = max(0.3, self.AGV_DISTANCE_WEIGHT - 0.02)
        
        self._normalize_agv_weights()
    
    def _optimize_yard_parameters(self, yard_metrics: Dict[str, Any]) -> None:
        """Optimize yard block allocation parameters based on performance."""
        utilization_std = yard_metrics.get('utilization_std', 0)
        
        if utilization_std > 0.2:  # High variance in utilization
            # Increase utilization weight to better balance blocks
            self.YARD_UTILIZATION_WEIGHT = min(0.35, self.YARD_UTILIZATION_WEIGHT + 0.05)
            self.YARD_DISTANCE_WEIGHT = max(0.15, self.YARD_DISTANCE_WEIGHT - 0.02)
        
        self._normalize_yard_weights()
    
    def _optimize_qc_parameters(self, qc_metrics: Dict[str, Any]) -> None:
        """Optimize QC allocation parameters based on performance."""
        efficiency_std = qc_metrics.get('efficiency_std', 0)
        
        if efficiency_std > 0.15:  # High variance in QC efficiency
            # Increase efficiency weight to favor better performing QCs
            self.QC_EFFICIENCY_WEIGHT = min(0.4, self.QC_EFFICIENCY_WEIGHT + 0.05)
            self.QC_LOAD_BALANCING_WEIGHT = max(0.3, self.QC_LOAD_BALANCING_WEIGHT - 0.02)
        
        self._normalize_qc_weights()
    
    def _normalize_agv_weights(self) -> None:
        """Ensure AGV weights sum to 1.0."""
        total = (self.AGV_DISTANCE_WEIGHT + self.AGV_CONGESTION_WEIGHT + 
                self.AGV_UTILIZATION_WEIGHT + self.AGV_PRIORITY_WEIGHT)
        
        if total != 1.0:
            factor = 1.0 / total
            self.AGV_DISTANCE_WEIGHT *= factor
            self.AGV_CONGESTION_WEIGHT *= factor
            self.AGV_UTILIZATION_WEIGHT *= factor
            self.AGV_PRIORITY_WEIGHT *= factor
    
    def _normalize_yard_weights(self) -> None:
        """Ensure yard block weights sum to 1.0."""
        total = (self.YARD_DISTANCE_WEIGHT + self.YARD_UTILIZATION_WEIGHT + 
                self.YARD_WAIT_TIME_WEIGHT + self.YARD_FUTURE_LOAD_WEIGHT + 
                self.YARD_CONTAINER_TYPE_WEIGHT)
        
        if total != 1.0:
            factor = 1.0 / total
            self.YARD_DISTANCE_WEIGHT *= factor
            self.YARD_UTILIZATION_WEIGHT *= factor
            self.YARD_WAIT_TIME_WEIGHT *= factor
            self.YARD_FUTURE_LOAD_WEIGHT *= factor
            self.YARD_CONTAINER_TYPE_WEIGHT *= factor
    
    def _normalize_qc_weights(self) -> None:
        """Ensure QC weights sum to 1.0."""
        total = (self.QC_LOAD_BALANCING_WEIGHT + self.QC_EFFICIENCY_WEIGHT + 
                self.QC_POSITION_WEIGHT + self.QC_CONTAINER_TYPE_WEIGHT)
        
        if total != 1.0:
            factor = 1.0 / total
            self.QC_LOAD_BALANCING_WEIGHT *= factor
            self.QC_EFFICIENCY_WEIGHT *= factor
            self.QC_POSITION_WEIGHT *= factor
            self.QC_CONTAINER_TYPE_WEIGHT *= factor
    
    # ============================================================================
    # SYSTEM RESET AND MAINTENANCE
    # ============================================================================
    
    def reset_learning_data(self) -> None:
        """Reset all learning data and historical information."""
        self.agv_utilization_history.clear()
        self.block_utilization_history.clear()
        self.qc_utilization_history.clear()
        self.qc_efficiency_scores.clear()
        self.batch_queue.clear()
        self.congestion_zones.clear()
        
        # Reset to default parameters
        self._initialize_optimization_parameters()
    
    def export_learning_data(self) -> Dict[str, Any]:
        """
        Export learning data for external analysis or backup.
        
        Returns:
            Dictionary containing all learning data and parameters
        """
        return {
            'agv_utilization_history': dict(self.agv_utilization_history),
            'block_utilization_history': dict(self.block_utilization_history),
            'qc_utilization_history': dict(self.qc_utilization_history),
            'qc_efficiency_scores': dict(self.qc_efficiency_scores),
            'parameters': {
                'agv_weights': {
                    'distance': self.AGV_DISTANCE_WEIGHT,
                    'congestion': self.AGV_CONGESTION_WEIGHT,
                    'utilization': self.AGV_UTILIZATION_WEIGHT,
                    'priority': self.AGV_PRIORITY_WEIGHT
                },
                'yard_weights': {
                    'distance': self.YARD_DISTANCE_WEIGHT,
                    'utilization': self.YARD_UTILIZATION_WEIGHT,
                    'wait_time': self.YARD_WAIT_TIME_WEIGHT,
                    'future_load': self.YARD_FUTURE_LOAD_WEIGHT,
                    'container_type': self.YARD_CONTAINER_TYPE_WEIGHT
                },
                'qc_weights': {
                    'load_balancing': self.QC_LOAD_BALANCING_WEIGHT,
                    'efficiency': self.QC_EFFICIENCY_WEIGHT,
                    'position': self.QC_POSITION_WEIGHT,
                    'container_type': self.QC_CONTAINER_TYPE_WEIGHT
                }
            },
            'export_timestamp': datetime.now().isoformat()
        }
    
    def import_learning_data(self, data: Dict[str, Any]) -> None:
        """
        Import learning data from external source.
        
        Args:
            data: Dictionary containing learning data and parameters
        """
        # Import historical data
        if 'agv_utilization_history' in data:
            self.agv_utilization_history.update(data['agv_utilization_history'])
        
        if 'block_utilization_history' in data:
            self.block_utilization_history.update(data['block_utilization_history'])
        
        if 'qc_utilization_history' in data:
            self.qc_utilization_history.update(data['qc_utilization_history'])
        
        if 'qc_efficiency_scores' in data:
            self.qc_efficiency_scores.update(data['qc_efficiency_scores'])
        
        # Import parameters if available
        if 'parameters' in data:
            params = data['parameters']
            
            if 'agv_weights' in params:
                agv_weights = params['agv_weights']
                self.AGV_DISTANCE_WEIGHT = agv_weights.get('distance', self.AGV_DISTANCE_WEIGHT)
                self.AGV_CONGESTION_WEIGHT = agv_weights.get('congestion', self.AGV_CONGESTION_WEIGHT)
                self.AGV_UTILIZATION_WEIGHT = agv_weights.get('utilization', self.AGV_UTILIZATION_WEIGHT)
                self.AGV_PRIORITY_WEIGHT = agv_weights.get('priority', self.AGV_PRIORITY_WEIGHT)
            
            if 'yard_weights' in params:
                yard_weights = params['yard_weights']
                self.YARD_DISTANCE_WEIGHT = yard_weights.get('distance', self.YARD_DISTANCE_WEIGHT)
                self.YARD_UTILIZATION_WEIGHT = yard_weights.get('utilization', self.YARD_UTILIZATION_WEIGHT)
                self.YARD_WAIT_TIME_WEIGHT = yard_weights.get('wait_time', self.YARD_WAIT_TIME_WEIGHT)
                self.YARD_FUTURE_LOAD_WEIGHT = yard_weights.get('future_load', self.YARD_FUTURE_LOAD_WEIGHT)
                self.YARD_CONTAINER_TYPE_WEIGHT = yard_weights.get('container_type', self.YARD_CONTAINER_TYPE_WEIGHT)
            
            if 'qc_weights' in params:
                qc_weights = params['qc_weights']
                self.QC_LOAD_BALANCING_WEIGHT = qc_weights.get('load_balancing', self.QC_LOAD_BALANCING_WEIGHT)
                self.QC_EFFICIENCY_WEIGHT = qc_weights.get('efficiency', self.QC_EFFICIENCY_WEIGHT)
                self.QC_POSITION_WEIGHT = qc_weights.get('position', self.QC_POSITION_WEIGHT)
                self.QC_CONTAINER_TYPE_WEIGHT = qc_weights.get('container_type', self.QC_CONTAINER_TYPE_WEIGHT)