import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ==========================================
# 1. CONSTANTS & UNIT CONVERSIONS
# ==========================================
INCH_TO_METER = 0.0254
PA_TO_MPA = 1e-6
GPA_TO_PA = 1e9
MPA_TO_PA = 1e6

# Geometry
WIDTH_INCH = 0.375
HEIGHT_INCH = 0.375
AREA = (WIDTH_INCH * INCH_TO_METER) * (HEIGHT_INCH * INCH_TO_METER)
# Moment of Inertia for Square: I = b*h^3 / 12
I_SECTION = ((WIDTH_INCH * INCH_TO_METER) * (HEIGHT_INCH * INCH_TO_METER)**3) / 12

# Material Properties (Poplar)
SIGMA_TENSION = 75 * MPA_TO_PA
SIGMA_COMPRESSION = 38 * MPA_TO_PA
E_TENSION = 10.4 * GPA_TO_PA
E_COMPRESSION = 8400 * MPA_TO_PA
DENSITY = 385  # kg/m^3

# ==========================================
# 2. TRUSS CLASS DEFINITION
# ==========================================
class TrussBridge:
    def __init__(self, height_C):
        self.height_C = height_C
        self.nodes = {}
        self.members = []
        self.member_names = []
        self.L_total = 0.0
        self.forces = {}      # Dictionary of member forces
        self.reactions = {}   # Dictionary of reaction forces
        self.stress_data = [] # List of dicts for reporting
        
        self._build_geometry()
        self._calculate_lengths()

    def _build_geometry(self):
        # Define Nodes (x, y) based on height h (y of C)
        # B and E scale proportionally (y = h/2)
        h = self.height_C
        self.nodes = {
            'A': np.array([0.0, 0.0]),
            'B': np.array([4.25, h / 2.0]),
            'C': np.array([8.5, h]),
            'D': np.array([8.5, 0.0]),
            'E': np.array([12.75, h / 2.0]),
            'F': np.array([17.0, 0.0]),
        }
        
        # Define Connectivity
        self.members = [
            ('A', 'B'), ('A', 'D'), 
            ('B', 'C'), ('B', 'D'), 
            ('C', 'D'), ('C', 'E'), 
            ('D', 'E'), ('D', 'F'), 
            ('E', 'F')
        ]
        self.member_names = [f"{m[0]}{m[1]}" for m in self.members]

    def _calculate_lengths(self):
        self.L_total = 0.0
        self.lengths = {}
        for m_idx, (n1, n2) in enumerate(self.members):
            p1 = self.nodes[n1]
            p2 = self.nodes[n2]
            length = np.linalg.norm(p2 - p1)
            self.lengths[self.member_names[m_idx]] = length
            self.L_total += length

    def solve_forces(self, load_P_newtons):
        """
        Solves the statically determinate truss using Matrix Method of Joints.
        Equation: [K]{F} = {L}
        Where {F} contains Member Forces and Reaction Forces.
        """
        num_nodes = len(self.nodes)
        num_members = len(self.members)
        # Unknowns: Member forces (9) + Reactions (Ax, Ay, Fy) (3) = 12
        # Equations: 2 * Nodes (6) = 12
        
        matrix_size = 2 * num_nodes
        K = np.zeros((matrix_size, matrix_size))
        L = np.zeros(matrix_size)
        
        node_keys = list(self.nodes.keys()) # ['A', 'B', 'C', 'D', 'E', 'F']
        node_map = {name: i for i, name in enumerate(node_keys)}
        
        # Populate Member coefficients
        for m_idx, (n1_name, n2_name) in enumerate(self.members):
            n1_idx = node_map[n1_name]
            n2_idx = node_map[n2_name]
            
            p1 = self.nodes[n1_name]
            p2 = self.nodes[n2_name]
            
            vec = p2 - p1
            length = np.linalg.norm(vec)
            cos_theta = vec[0] / length
            sin_theta = vec[1] / length
            
            # Force exerts Pull on Node 1 (if tension) -> acts in direction of vector
            # Coefficients for Node 1 (Row: 2*n1, 2*n1+1)
            K[2*n1_idx, m_idx] = cos_theta
            K[2*n1_idx + 1, m_idx] = sin_theta
            
            # Force exerts Pull on Node 2 (if tension) -> acts in opposite direction
            # Coefficients for Node 2
            K[2*n2_idx, m_idx] = -cos_theta
            K[2*n2_idx + 1, m_idx] = -sin_theta

        # Populate Reaction coefficients (Reactions assumed Positive X/Y)
        # Unknown indices: Members are 0..8. Reactions will be 9, 10, 11
        
        # Reaction Ax at Node A (Index 0) -> X direction
        idx_Ax = num_members
        K[2*node_map['A'], idx_Ax] = 1.0
        
        # Reaction Ay at Node A (Index 0) -> Y direction
        idx_Ay = num_members + 1
        K[2*node_map['A'] + 1, idx_Ay] = 1.0
        
        # Reaction Fy at Node F (Index 5) -> Y direction
        idx_Fy = num_members + 2
        K[2*node_map['F'] + 1, idx_Fy] = 1.0
        
        # Load Vector
        # Load P applied at Node D (Index 3), downwards (-y)
        # Row for Fy at Node D
        L[2*node_map['D'] + 1] = -load_P_newtons 
        
        # Solve
        try:
            solution = np.linalg.solve(K, L)
        except np.linalg.LinAlgError:
            # Unstable geometry
            return False

        # Parse Results
        for i, m_name in enumerate(self.member_names):
            self.forces[m_name] = solution[i]
            
        self.reactions['Ax'] = solution[idx_Ax]
        self.reactions['Ay'] = solution[idx_Ay]
        self.reactions['Fy'] = solution[idx_Fy]
        
        return True

    def analyze_capacity(self):
        """
        Calculates stresses and determines the failure mode and max load.
        Assumes self.forces are calculated for a unit load (P=1.0).
        """
        
        # We solved for P = 1.0 N. We need to find scale factor S such that
        # S * Force <= Capacity
        
        min_scale_factor = float('inf')
        limiting_component = ""
        failure_mode = ""
        
        self.stress_data = []

        # Check Members
        for m_name in self.member_names:
            force_unit = self.forces[m_name]
            length = self.lengths[m_name]
            
            # 1. Tensile / Compressive Strength
            if force_unit > 1e-9: # Tension
                capacity = SIGMA_TENSION * AREA
                mode = "Tension"
                limit_load = capacity / abs(force_unit)
                stress_unit = force_unit / AREA
                
            elif force_unit < -1e-9: # Compression
                # Material Compressive Strength
                cap_mat = SIGMA_COMPRESSION * AREA
                
                # Euler Buckling: P_cr = (pi^2 * E * I) / L^2
                # Use E_compression
                cap_buckling = (np.pi**2 * E_COMPRESSION * I_SECTION) / (length**2)
                
                capacity = min(cap_mat, cap_buckling)
                mode = "Compression (Mat)" if cap_mat < cap_buckling else "Compression (Buckling)"
                limit_load = capacity / abs(force_unit)
                stress_unit = force_unit / AREA
            else:
                mode = "Zero Force"
                limit_load = float('inf')
                stress_unit = 0

            if limit_load < min_scale_factor:
                min_scale_factor = limit_load
                limiting_component = m_name
                failure_mode = mode
            
            # 2. Bearing Check (Special Rabbet Joints C and D)
            # Identify joints for this member
            joints = [m_name[0], m_name[1]]
            for j in joints:
                # Check if this joint is special
                bearing_area_factor = 0.5 if j in ['C', 'D'] else 1.0
                bearing_cap = SIGMA_COMPRESSION * (AREA * bearing_area_factor)
                
                limit_bearing = bearing_cap / abs(force_unit) if abs(force_unit) > 1e-9 else float('inf')
                
                if limit_bearing < min_scale_factor:
                    min_scale_factor = limit_bearing
                    limiting_component = f"{m_name} @ {j}"
                    failure_mode = "Bearing"

            # Store data for P=1 (will scale later for display)
            self.stress_data.append({
                'Member': m_name,
                'Length (m)': length,
                'Force_Unit': force_unit,
                'Stress_Unit': stress_unit
            })

        return min_scale_factor, limiting_component, failure_mode

# ==========================================
# 3. ANALYSIS FUNCTIONS
# ==========================================

def run_full_sweep():
    heights = np.linspace(1.0, 8.0, 30)
    results = []

    for h in heights:
        bridge = TrussBridge(h)
        # Solve for Unit Load P = 1 N
        valid = bridge.solve_forces(1.0)
        if not valid:
            continue
            
        max_load, limiter, mode = bridge.analyze_capacity()
        
        # PI Calculation: (Load / Length) or (Length / Load)
        # Prompt says: "PI = total length / max load" AND "PI = max load / total length"
        # Standard efficiency is Load/Material. We will use PI = MaxLoad / TotalLength (N/m)
        pi_val = max_load / bridge.L_total
        
        results.append({
            'Height': h,
            'Total_Length': bridge.L_total,
            'Max_Load': max_load,
            'PI': pi_val,
            'Limiter': limiter,
            'Mode': mode
        })
    
    return pd.DataFrame(results)

def run_detailed_single(h):
    bridge = TrussBridge(h)
    bridge.solve_forces(1.0)
    max_load, limiter, mode = bridge.analyze_capacity()
    
    print(f"-"*40)
    print(f"DETAILED ANALYSIS AT HEIGHT = {h} m")
    print(f"-"*40)
    print(f"Total Length: {bridge.L_total:.2f} m")
    print(f"Max Allowable Load (P): {max_load:.2f} N")
    print(f"Governing Failure: {limiter} ({mode})")
    print(f"PI Value (P_max / L_total): {max_load/bridge.L_total:.2f} N/m")
    print(f"-"*40)
    
    print("\nREACTIONS (at Max Load):")
    print(f"Ax: {bridge.reactions['Ax']*max_load:.2f} N")
    print(f"Ay: {bridge.reactions['Ay']*max_load:.2f} N")
    print(f"Fy: {bridge.reactions['Fy']*max_load:.2f} N")
    
    print("\nMEMBER DETAILS (at Max Load):")
    print(f"{'Member':<8} | {'Force (N)':<12} | {'Stress (MPa)':<12} | {'Shear/Bearing Check':<20}")
    print("-" * 60)
    
    for item in bridge.stress_data:
        f_real = item['Force_Unit'] * max_load
        s_real_mpa = (item['Stress_Unit'] * max_load) / 1e6
        
        # Calculate simplified bearing status
        m = item['Member']
        bearing_note = "OK"
        
        # Determine bearing capacity used (for display only)
        j1, j2 = m[0], m[1]
        rabbet_joints = []
        if j1 in ['C','D']: rabbet_joints.append(j1)
        if j2 in ['C','D']: rabbet_joints.append(j2)
        
        if rabbet_joints:
             bearing_note = f"Rabbet @ {','.join(rabbet_joints)}"
        
        print(f"{item['Member']:<8} | {f_real:<12.2f} | {s_real_mpa:<12.2f} | {bearing_note:<20}")
    print("-" * 60)

# ==========================================
# 4. MAIN EXECUTION & PLOTTING
# ==========================================

if __name__ == "__main__":
    # 1. Run Sweep
    df = run_full_sweep()
    
    # 2. Fit Curve (Polyfit degree 3)
    z = np.polyfit(df['Height'], df['PI'], 3)
    p = np.poly1d(z)
    print("\nAnalytical Expression for PI(h):")
    print(f"PI(h) = {z[0]:.4f}h^3 + {z[1]:.4f}h^2 + {z[2]:.4f}h + {z[3]:.4f}")
    
    # 3. Find Optimum
    best_row = df.loc[df['PI'].idxmax()]
    print(f"\nOptimal Height: {best_row['Height']:.2f} m")
    print(f"Max PI: {best_row['PI']:.2f}")
    
    # 4. Detailed Report for Default Height (5.0m)
    run_detailed_single(5.0)

    # 5. Plotting
    plt.figure(figsize=(12, 8))
    
    # Plot PI vs Height
    plt.subplot(2, 1, 1)
    plt.plot(df['Height'], df['PI'], 'o-', label='Simulated Data')
    plt.plot(df['Height'], p(df['Height']), 'r--', label='Polyfit Trend')
    plt.title('Structural Efficiency (PI) vs Bridge Height')
    plt.ylabel('PI (Load N / Length m)')
    plt.xlabel('Height of Joint C (m)')
    plt.grid(True)
    plt.legend()
    
    # Plot Max Load vs Height
    plt.subplot(2, 1, 2)
    plt.plot(df['Height'], df['Max_Load'], 'g-')
    plt.title('Maximum Allowable Load vs Bridge Height')
    plt.ylabel('Max Load P (N)')
    plt.xlabel('Height of Joint C (m)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Optional: Export to CSV
    # df.to_csv("truss_analysis_results.csv", index=False)