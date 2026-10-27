using Plots: HSV, hex, Colorant # this should be loaded before pyplot to avoid error
using PyPlot
PyPlot.svg(false)

mmpi = 25.4 # mm per inch (matplotlib)
# ppmm = 2.834646 # points per mm (Plots GR to illustrator)

rcParams = PyPlot.PyDict(PyPlot.matplotlib."rcParams")
rcParams["svg.fonttype"] = "none"
rcParams["font.family"] = "arial"
rcParams["font.size"] = 7
rcParams["axes.labelsize"] = 8
rcParams["axes.linewidth"] = 1.0
rcParams["lines.linewidth"] = 1.0
rcParams["figure.figsize"] = (40 / mmpi, 40 / mmpi)
rcParams["figure.dpi"] = 108.79/1.25 # gives physical size when printed
rcParams["lines.dashdot_pattern"] = [3.8, 1.6, 1.0, 1.6]


function hexHSV(H, S, V)
    return "#" * hex(HSV(H, S, V))
end
function hexHSV(color::HSV{Float64})
    return hexHSV(color.h, color.s, color.v)
end
function mix_alpha(color::String, alpha::Float64)
    colorHSV = HSV(parse(Colorant, color))
    return hexHSV(colorHSV.h, alpha*colorHSV.s, (1-alpha) + alpha*colorHSV.v)
end

struct method_format
    label::String
    label_abrv::String
    color::String
    fill_color::String
end

# Define format for each depicted method
method_formats = Dict(
    :s => method_format("Spiking", "S", "#76c265", "#1e5226"),
    :hdr => method_format("History-dependent rate", "HDR", "#18441a", "#3f6b2e"),
    :or => method_format("Ordinary rate", "Ord", "#ababab", "#ababab"),
    :op => method_format("Optimised kernels (per neuron)", "OptN", "#53538a", "#53538a"),
    :opg => method_format("Optimised kernel (shared)", "Opt", "#53538a", "#53538a"),
    :lr => method_format("Linear response", "LinRes", "#507aa3", "#6e7d8a")
)
all_methods = collect(keys(method_formats))

# Define colors per layer
colors_light = ["#33a3dc", "#e17c51", "#ef5ba1"]
colors_dark = ["#003650", "#4e2207", "#560934"]

nothing


# all_method_labels = ["Spiking", "History-dependent rate", "Ordinary rate", "Linear-nonlinear cascade"]
# all_method_labels_short = ["S", "HDR", "OR", "LNC"]
# all_method_fillcolors = [hexHSV(120, 0.56, 0.9), hexHSV(120, 0.56, 0.5), hexHSV(0, 0, 0.67), hexHSV(240, 0., 0.33)]
# all_method_colors = [hexHSV(120, 0.56, 0.77), hexHSV(120, 0.56, 0.5), hexHSV(0, 0, 0.67), hexHSV(240, 0., 0.33)]
# all_method_fillcolors = ["#7adb54", "#3f6b2e", "#ababab", "#545454"] # nearly identical to above lines
# all_method_colors = ["#56c456", "#224c22", "#ababab", "#545454"] 