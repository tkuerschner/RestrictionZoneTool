import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import rasterio
from rasterio.windows import from_bounds
import os
import base64
import io
import sys


class RiskMappingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Restriction Zone Assessment Tool")
        self.root.geometry("1560x1040")

        self.prediction_data = None
        self.filtered_data = None
        
        self.selection_active = False
        self.selection_start = None
        self.selection_end = None
        self.selection_rect = None
        self.is_dragging = False
        
        self.event_connections = []

        self.prediction_data = self.load_prediction_data()

        self.setup_ui()
        self.show_extent()

    def load_prediction_data(self):
        if getattr(sys, 'frozen', False):
            app_dir = os.path.dirname(sys.executable)
        else:
            app_dir = os.path.dirname(os.path.abspath(__file__))
        
        csv_path = os.path.join(app_dir, "data", "pred_map.csv")
        
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                return df
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load prediction data: {str(e)}")
        else:
            messagebox.showerror("Error", f"Prediction data file not found at: {csv_path}")
        return None

    def setup_ui(self):
        default_font = ('TkDefaultFont', 16)
        button_font = ('TkDefaultFont', 16, 'bold')
        
        self.root.option_add('*TButton*font', button_font)
        self.root.option_add('*TLabel*font', default_font)
        
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)

        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="20")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 20))

        ttk.Label(control_frame, text="Select Area:", font=default_font).grid(row=0, column=0, sticky=tk.W, pady=(0, 12))
        self.select_button = ttk.Button(control_frame, text="Enable Selection", command=self.toggle_selection, width=30)
        self.select_button.grid(row=1, column=0, sticky=tk.W, pady=(0, 15))
        
        ttk.Button(control_frame, text="Clear Selection", command=self.clear_selection, width=30).grid(row=2, column=0, sticky=tk.W, pady=(0, 15))

        ttk.Button(control_frame, text="Reset View", command=self.reset_view, width=30).grid(row=3, column=0, sticky=tk.W, pady=(0, 30))

        ttk.Button(control_frame, text="Process Data", command=self.process_data, width=30).grid(row=4, column=0, sticky=tk.W, pady=(0, 15))

        ttk.Button(control_frame, text="Save Plot", command=self.save_plot, width=30).grid(row=5, column=0, sticky=tk.W, pady=(0, 15))

        exit_style = ttk.Style()
        exit_style.configure('Red.TButton', foreground='red')
        exit_button = ttk.Button(control_frame, text="Exit", command=self.exit_application, width=30, style='Red.TButton')
        exit_button.grid(row=6, column=0, sticky=tk.W, pady=(0, 15))

        self.status_var = tk.StringVar(value="Ready")
        status_label = ttk.Label(control_frame, textvariable=self.status_var, foreground="blue", font=default_font)
        status_label.grid(row=7, column=0, sticky=tk.W, pady=(30, 0))

        map_frame = ttk.LabelFrame(main_frame, text="Exclusion Zone Map", padding="20")
        map_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        map_frame.columnconfigure(0, weight=1)
        map_frame.rowconfigure(0, weight=1)

        self.fig, self.ax = plt.subplots(figsize=(10, 7.5))
        self.canvas = FigureCanvasTkAgg(self.fig, map_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.connect_mouse_events()

        self.ax.set_title("Exclusion Zone Assessment Map - Data Extent", fontsize=18)
        self.ax.set_xlabel("Longitude", fontsize=16)
        self.ax.set_ylabel("Latitude", fontsize=16)
        self.ax.tick_params(axis='both', which='major', labelsize=14)
        self.canvas.draw()

        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.grid(row=1, column=1, sticky=(tk.E, tk.S), pady=(10, 0))

        ttk.Button(bottom_frame, text="About", command=self.show_about, width=10).grid(row=0, column=0, padx=(0, 10))

        version_label = ttk.Label(bottom_frame, text="v0.2.6", font=('TkDefaultFont', 12), foreground="gray")
        version_label.grid(row=0, column=1)

    def show_extent(self):
        if self.prediction_data is not None:
            self.ax.clear()
            
            sample_size = min(5000, len(self.prediction_data))
            if len(self.prediction_data) > sample_size:
                display_data = self.prediction_data.sample(n=sample_size, random_state=42)
                title_suffix = f"(showing {sample_size:,} of {len(self.prediction_data):,} points)"
            else:
                display_data = self.prediction_data
                title_suffix = f"({len(self.prediction_data):,} points)"
            
            self.ax.scatter(
                display_data['longitude'],
                display_data['latitude'],
                c=display_data['radius'],
                cmap='viridis',
                alpha=0.4,
                s=1,
                label='Data Points'
            )
            
            self.ax.set_title(f"Exclusion Zone Assessment Map - Data Extent {title_suffix}\n(Enable selection to choose area)", fontsize=18)
            self.ax.set_xlabel("Longitude", fontsize=16)
            self.ax.set_ylabel("Latitude", fontsize=16)
            self.ax.tick_params(axis='both', which='major', labelsize=14)
            self.ax.grid(True, alpha=0.3)
            
            lon_min, lon_max = self.prediction_data['longitude'].min(), self.prediction_data['longitude'].max()
            lat_min, lat_max = self.prediction_data['latitude'].min(), self.prediction_data['latitude'].max()
            
            lon_padding = (lon_max - lon_min) * 0.05
            lat_padding = (lat_max - lat_min) * 0.05
            
            self.ax.set_xlim(lon_min - lon_padding, lon_max + lon_padding)
            self.ax.set_ylim(lat_min - lat_padding, lat_max + lat_padding)
            
            self.canvas.draw()

    def toggle_selection(self):
        self.selection_active = not self.selection_active
        if self.selection_active:
            self.select_button.config(text="Disable Selection")
            self.status_var.set("Selection mode active - Click and drag to select area")
        else:
            self.select_button.config(text="Enable Selection")
            self.status_var.set("Selection mode disabled")

    def clear_selection(self):
        if self.selection_rect:
            self.selection_rect.remove()
            self.selection_rect = None
        self.selection_start = None
        self.selection_end = None
        self.is_dragging = False
        self.canvas.draw()
        self.status_var.set("Selection cleared")

    def reset_view(self):
        if self.selection_rect:
            try:
                self.selection_rect.remove()
            except:
                pass
            self.selection_rect = None
        
        self.selection_start = None
        self.selection_end = None
        self.is_dragging = False
        
        self.filtered_data = None
        
        if hasattr(self, 'colorbar'):
            try:
                self.colorbar.remove()
            except:
                pass
            delattr(self, 'colorbar')
        
        self.selection_active = False
        self.select_button.config(text="Enable Selection")
        
        self.ax.clear()
        
        self.show_extent()
        
        self.status_var.set("Ready - View reset to initial state")

    def on_press(self, event):
        if not self.selection_active or event.inaxes != self.ax:
            return
        
        if self.selection_rect:
            self.selection_rect.remove()
            self.selection_rect = None
        
        self.selection_start = (event.xdata, event.ydata)
        self.selection_end = None
        self.is_dragging = True
        self.status_var.set("Drag to select area...")

    def on_motion(self, event):
        if not self.selection_active or not self.selection_start or not self.is_dragging or event.inaxes != self.ax:
            return
        
        if self.selection_rect:
            self.selection_rect.remove()
        
        x1, y1 = self.selection_start
        x2, y2 = event.xdata, event.ydata
        
        width = x2 - x1
        height = y2 - y1
        
        self.selection_rect = plt.Rectangle((x1, y1), width, height, 
                                          fill=False, edgecolor='red', 
                                          linewidth=2, linestyle='--')
        self.ax.add_patch(self.selection_rect)
        self.canvas.draw_idle()

    def on_release(self, event):
        if not self.selection_active or not self.selection_start or not self.is_dragging or event.inaxes != self.ax:
            return
        
        self.selection_end = (event.xdata, event.ydata)
        self.is_dragging = False
        
        x1, y1 = self.selection_start
        x2, y2 = self.selection_end
        
        min_lon, max_lon = min(x1, x2), max(x1, x2)
        min_lat, max_lat = min(y1, y2), max(y1, y2)
        
        if self.selection_rect:
            self.selection_rect.remove()
        
        self.selection_rect = plt.Rectangle((min_lon, min_lat), max_lon - min_lon, max_lat - min_lat, 
                                          fill=False, edgecolor='red', 
                                          linewidth=2, linestyle='-')
        self.ax.add_patch(self.selection_rect)
        self.canvas.draw()
        
        self.status_var.set(f"Selected area: Lon [{min_lon:.3f}, {max_lon:.3f}], Lat [{min_lat:.3f}, {max_lat:.3f}]")

    def process_data(self):
        try:
            if self.prediction_data is None:
                messagebox.showwarning("Warning", "Prediction data not loaded")
                return

            selected_area = self.get_selected_area()
            if not selected_area:
                messagebox.showwarning("Warning", "No area selected. Please select an area first.")
                return

            min_lon, max_lon, min_lat, max_lat = selected_area
            filtered_data = self.prediction_data[
                (self.prediction_data['longitude'] >= min_lon) &
                (self.prediction_data['longitude'] <= max_lon) &
                (self.prediction_data['latitude'] >= min_lat) &
                (self.prediction_data['latitude'] <= max_lat)
            ]

            if filtered_data.empty:
                messagebox.showwarning("Warning", "No data points found in selected area")
                return

            self.filtered_data = filtered_data

            self.update_plot()

            self.status_var.set(f"Processed {len(filtered_data)} points in selected area")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to process data: {str(e)}")

    def get_selected_area(self):
        if not self.selection_start or not self.selection_end:
            return None
        
        x1, y1 = self.selection_start
        x2, y2 = self.selection_end
        
        min_lon, max_lon = min(x1, x2), max(x1, x2)
        min_lat, max_lat = min(y1, y2), max(y1, y2)
        
        return min_lon, max_lon, min_lat, max_lat

    def update_plot(self):
        self.ax.clear()

        if self.filtered_data is not None and not self.filtered_data.empty:
            heatmap = self.ax.scatter(
                self.filtered_data['longitude'],
                self.filtered_data['latitude'],
                c=self.filtered_data['radius'],
                cmap='RdYlBu_r',
                alpha=0.7,
                s=30
            )

            if hasattr(self, 'colorbar'):
                self.colorbar.remove()
            self.colorbar = self.fig.colorbar(heatmap, ax=self.ax, label='Radius (meters)')
            self.colorbar.ax.tick_params(labelsize=14)
            self.colorbar.set_label('Radius (meters)', fontsize=16)

            self.ax.set_title(f"Exclusion Zone Assessment Heatmap\n({len(self.filtered_data)} points)", fontsize=18)
        else:
            self.ax.set_title("Exclusion Zone Assessment Map", fontsize=18)

        self.ax.set_xlabel("Longitude", fontsize=16)
        self.ax.set_ylabel("Latitude", fontsize=16)
        self.ax.tick_params(axis='both', which='major', labelsize=14)
        self.ax.grid(True, alpha=0.3)

        self.canvas.draw()

    def save_plot(self):
        if self.filtered_data is None or self.filtered_data.empty:
            messagebox.showwarning("Warning", "No data to save. Please process data first.")
            return

        file_path = filedialog.asksaveasfilename(
            title="Save plot",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
        )

        if file_path:
            try:
                self.fig.savefig(file_path, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Plot saved to {file_path}")
                self.status_var.set(f"Plot saved to {os.path.basename(file_path)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save plot: {str(e)}")

    def exit_application(self):
        self.root.quit()

    def show_about(self):
        messagebox.showinfo("About", "Exclusion Zone Assessment Mapping Tool\nVersion 0.2.6\nDeveloped by Tobias Kürschner & Elodie Wielgus")

    def connect_mouse_events(self):
        self.disconnect_mouse_events()
        
        self.event_connections.append(self.canvas.mpl_connect('button_press_event', self.on_press))
        self.event_connections.append(self.canvas.mpl_connect('motion_notify_event', self.on_motion))
        self.event_connections.append(self.canvas.mpl_connect('button_release_event', self.on_release))
    
    def disconnect_mouse_events(self):
        for connection_id in self.event_connections:
            try:
                self.canvas.mpl_disconnect(connection_id)
            except:
                pass
        self.event_connections.clear()

def main():
    root = tk.Tk()
    app = RiskMappingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
