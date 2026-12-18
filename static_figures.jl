using CSV, DataFrames, CairoMakie, Statistics, Random

out = joinpath(@__DIR__, "report_figures")
mkpath(out)

# This is the main file
df = CSV.read(joinpath(@__DIR__, "heart.csv"), DataFrame)

# A4 with 1 inch margins: usable width = 210 mm - 2 * 25.4 mm = 159.2 mm = 451 pt
W = 451

set_theme!(
    fontsize = 11,
    font = "New Computer Modern Sans",
    Axis = (xgridvisible = false, ygridvisible = false, font = "New Computer Modern Sans"),
)

# IGNORE : Color Pallete Only
red = "#D62839"
orange = "#FF8C1A"
light_orange = "#FFC27A"
dark_orange = "#C75F00"
violet = "#8B2FC9"
light_violet = "#C58BEA"
dark_violet = "#4A1A73"
white = "#FFFFFF"

rng = MersenneTwister(1)

d0 = df[df.target .== 0, :]                                    # no disease
d1 = df[df.target .== 1, :]                                    # heart disease
f0 = df[(df.target .== 0) .& (df.sex .== 0), :]                # female, no disease
f1 = df[(df.target .== 1) .& (df.sex .== 0), :]                # female, heart disease
m0 = df[(df.target .== 0) .& (df.sex .== 1), :]                # male, no disease
m1 = df[(df.target .== 1) .& (df.sex .== 1), :]                # male, heart disease
tcol = ifelse.(df.target .== 0, orange, violet)                # point color by target
N = fill(1.0, nrow(df))

const q_names = ["Age", "Resting BP", "Cholesterol", "Thalach", "ST Depression"]
const q_var = [:age, :trestbps, :chol, :thalach, :oldpeak]
const c_var = [:sex, :cp, :fbs, :restecg, :exang, :slope, :ca, :thal]

# ============================================================================
# Fig 01: boxplots for detecting outliers (univariate quantitative: violet 0.5)
# ============================================================================
fig01 = Figure(size = (W, 190))
for i in 1:5
    ax = Axis(fig01[1, i], xlabel = q_names[i], xticks = [], xautolimitmargin = (1, 1))
    boxplot!(ax, N, df[!, q_var[i]],
        width = 0.10,
        whiskerwidth = 0.5,
        color = (violet, 0.50),
        strokecolor = violet,
        strokewidth = 1,
        mediancolor = violet,
        whiskercolor = violet,
        outliercolor = (violet, 0.50),
        outlierstrokewidth = 1,
        outlierstrokecolor = violet,
    )
end
save(joinpath(out, "fig01_boxplots_quantitative.svg"), fig01)

# ============================================================================
# Fig 02: frequency bars for the categorical variables (categorical: red)
# ============================================================================
fig02 = Figure(size = (W, 340))
for i in 1:8
    cnt = combine(groupby(df, c_var[i], sort = true), nrow => :n)
    ax = Axis(fig02[div(i - 1, 4) + 1, mod(i - 1, 4) + 1], xlabel = string(c_var[i]),
              xticks = (1:nrow(cnt), string.(cnt[!, c_var[i]])))
    barplot!(ax, 1:nrow(cnt), cnt.n, color = (red, 0.5))
end
save(joinpath(out, "fig02_frequency_bars_categorical.svg"), fig02)

# ============================================================================
# Fig 03: histograms with KDE (univariate quantitative: violet 0.5), 2 x 3 grid
# ============================================================================
fig03 = Figure(size = (W, 330))
for i in 1:5
    ax = Axis(fig03[div(i - 1, 3) + 1, mod(i - 1, 3) + 1], xlabel = q_names[i])
    x = Float64.(df[!, q_var[i]])
    g = collect(range(minimum(x), maximum(x), length = 200))
    h = 1.06 * std(x) * length(x)^(-1 / 5)
    k = vec(sum(exp.(-0.5 .* ((reshape(g, :, 1) .- reshape(x, 1, :)) ./ h) .^ 2), dims = 2))
    hist!(ax, x, bins = 20, color = (violet, 0.5), strokecolor = :white, strokewidth = 0.5)
    lines!(ax, g, k .* (maximum(x) - minimum(x)) ./ (20 * h * sqrt(2π)), color = dark_violet, linewidth = 2)
end
save(joinpath(out, "fig03_histograms_kde_quantitative.svg"), fig03)

# ============================================================================
# Fig 04: age vs maximum heart rate with fitted line
# ============================================================================
x = Float64.(df.age)
y = Float64.(df.thalach)
n = length(x)
r = cor(x, y)
b = [ones(n) x] \ y
fig04 = Figure(size = (W, W))
ax = Axis(fig04[1, 1], aspect = 1, xlabel = "Age (years)", ylabel = "Maximum heart rate (bpm)")
scatter!(ax, x, y, color = (violet, 0.6), markersize = 7)
lines!(ax, [minimum(x), maximum(x)], [b[1] + b[2] * minimum(x), b[1] + b[2] * maximum(x)],
       color = dark_violet, linewidth = 2)
save(joinpath(out, "fig04_scatter_age_vs_thalach_pearson.svg"), fig04)

# ============================================================================
# Fig 05: Pearson correlation matrix (discrete color steps, colorbar matched to plot area height)
# ============================================================================
X = Matrix{Float64}(df[:, q_var])
C = cor(X)
plot_side = 280                                  # fixed plot-area size so the colorbar can match it
fig05 = Figure(size = (W, W + 20))
ax = Axis(fig05[1, 1], width = plot_side, height = plot_side,
          xticks = (1:5, q_names), yticks = (1:5, q_names), yreversed = true,
          xticklabelrotation = pi / 4)
hm = heatmap!(ax, 1:5, 1:5, C,
              colormap = cgrad([dark_violet, light_orange, red], 10, categorical = true),
              colorrange = (-1, 1))
for i in 1:5, j in 1:5
    text!(ax, i, j, text = string(round(C[i, j], digits = 2)), align = (:center, :center),
          color = abs(C[i, j]) > 0.6 ? :white : :black)
end
Colorbar(fig05[1, 2], hm, ticks = -1:0.2:1, height = plot_side, tellheight = false)
save(joinpath(out, "fig05_correlation_matrix_pearson.svg"), fig05)

# ============================================================================
# Fig 06: scatterplot matrix colored by target (5 x 5)
# rows = y variable, columns = x variable
# diagonal = density of the variable, one curve per target
# one shared legend below the grid
# ============================================================================
fig06 = Figure(size = (W, W + 30))
for i in 1:5, j in 1:5
    ax = Axis(fig06[i, j], xlabel = i == 5 ? q_names[j] : "", ylabel = j == 1 ? q_names[i] : "",
              xticklabelsize = 5, xticklabelrotation = 0.5, yticklabelsize = 5, yticklabelrotation = 0.5)

    if i == j
        density!(ax, Float64.(d0[!, q_var[i]]), color = (orange, 0.35),
                 strokecolor = orange, strokewidth = 2)
        density!(ax, Float64.(d1[!, q_var[i]]), color = (violet, 0.35),
                 strokecolor = violet, strokewidth = 2)
    else
        scatter!(ax, df[!, q_var[j]], df[!, q_var[i]], color = tcol, markersize = 3)
    end

    i < 5 && hidexdecorations!(ax, grid = false, label = false)
    j > 1 && hideydecorations!(ax, grid = false, label = false)
end

Legend(fig06[6, 1:5],
    [PolyElement(color = (orange, 0.35), strokecolor = orange, strokewidth = 2),
     PolyElement(color = (violet, 0.35), strokecolor = violet, strokewidth = 2)],
    ["no disease", "heart disease"],
    orientation = :horizontal, tellwidth = false, tellheight = true,
    labelsize = 7, patchsize = (8, 8))
save(joinpath(out, "fig06_scatterplot_matrix_by_target.svg"), fig06)

# ============================================================================
# Fig 07: chest pain counts by target, grouped bars (comparison: orange vs violet)
# ============================================================================
c0 = combine(groupby(d0, :cp, sort = true), nrow => :n)
c1 = combine(groupby(d1, :cp, sort = true), nrow => :n)
fig07 = Figure(size = (W, W))
ax = Axis(fig07[1, 1], aspect = 1, xlabel = "Chest pain type (cp)", ylabel = "Count",
          xticks = (0:3, string.(0:3)))
barplot!(ax, c0.cp .- 0.19, c0.n, width = 0.38, color = orange, label = "no disease")
barplot!(ax, c1.cp .+ 0.19, c1.n, width = 0.38, color = violet, label = "heart disease")
axislegend(ax, position = :rt, labelsize = 7, patchsize = (8, 8))
save(joinpath(out, "fig07_grouped_bar_chest_pain_by_target.svg"), fig07)

# ============================================================================
# Fig 08: mosaic, sex (columns) by target (segments)
# ============================================================================
n = nrow(df)
nfemale = nrow(f0) + nrow(f1)
nmale = nrow(m0) + nrow(m1)
wf = nfemale / n
wm = nmale / n
pf = nrow(f0) / nfemale          # share of no disease among females
pm = nrow(m0) / nmale            # share of no disease among males

fig08 = Figure(size = (W, W))
ax = Axis(fig08[1, 1], aspect = 1)
poly!(ax, Rect2f(0, 0, wf, pf), color = orange, strokecolor = :white, strokewidth = 2)
poly!(ax, Rect2f(0, pf, wf, 1 - pf), color = violet, strokecolor = :white, strokewidth = 2)
poly!(ax, Rect2f(wf, 0, wm, pm), color = orange, strokecolor = :white, strokewidth = 2)
poly!(ax, Rect2f(wf, pm, wm, 1 - pm), color = violet, strokecolor = :white, strokewidth = 2)
text!(ax, wf / 2, pf / 2, text = "no disease\n$(round(Int, 100pf))%", align = (:center, :center), color = :white)
text!(ax, wf / 2, pf + (1 - pf) / 2, text = "heart disease\n$(round(Int, 100 * (1 - pf)))%", align = (:center, :center), color = :white)
text!(ax, wf + wm / 2, pm / 2, text = "no disease\n$(round(Int, 100pm))%", align = (:center, :center), color = :white)
text!(ax, wf + wm / 2, pm + (1 - pm) / 2, text = "heart disease\n$(round(Int, 100 * (1 - pm)))%", align = (:center, :center), color = :white)
text!(ax, wf / 2, -0.04, text = "female", align = (:center, :top))
text!(ax, wf + wm / 2, -0.04, text = "male", align = (:center, :top))
xlims!(ax, 0, 1)
ylims!(ax, -0.08, 1)
hidedecorations!(ax)
save(joinpath(out, "fig08_mosaic_sex_by_target.svg"), fig08)

# ============================================================================
# Fig 09: symmetric violin of ST depression by target, with box and faint raw points
# ============================================================================
fig09 = Figure(size = (W, W))
ax = Axis(fig09[1, 1], aspect = 1, xticks = ([0, 1], ["no disease", "heart disease"]),
          ylabel = "ST depression (mm)")
for t in 0:1
    sub = df[df.target .== t, :]
    c = t == 0 ? orange : violet
    dc = t == 0 ? dark_orange : dark_violet
    dcc = t == 0 ? light_orange : light_violet
    violin!(ax, fill(Float64(t), nrow(sub)), sub.oldpeak, color = c, strokecolor = dc, strokewidth = 1)
    xs = fill(Float64(t), nrow(sub)) .+ 0.12 .* (rand(rng, nrow(sub)) .- 0.5)
    scatter!(ax, xs, sub.oldpeak, color = :transparent, strokecolor = (dc, 0.35),
             strokewidth = 0.5, markersize = 4)
    boxplot!(ax, fill(Float64(t), nrow(sub)), sub.oldpeak, width = 0.06, color = dcc,
             strokecolor = dc, strokewidth = 1, mediancolor = dc, whiskercolor = dc, show_outliers = false)
end
save(joinpath(out, "fig09_violin_symmetric_oldpeak_by_target.svg"), fig09)

# ============================================================================
# Fig 10: split violin of age, left half female, right half male
# halves colored by sex (female orange, male violet), legend instead of title labels
# ============================================================================
fig10 = Figure(size = (W, W))
ax = Axis(fig10[1, 1], aspect = 1, xticks = ([0, 1], ["no disease", "heart disease"]),
          ylabel = "Age (years)")
for t in 0:1, s in 0:1
    sub = df[(df.target .== t) .& (df.sex .== s), :]
    side = s == 0 ? :left : :right
    c = s == 0 ? orange : violet
    dc = s == 0 ? dark_orange : dark_violet
    dcc = s == 0 ? light_orange : light_violet
    offset = s == 0 ? -0.035 : 0.035
    violin!(ax, fill(Float64(t), nrow(sub)), sub.age, side = side, color = c, strokecolor = dc, strokewidth = 1)
    boxplot!(ax, fill(t + offset, nrow(sub)), sub.age, width = 0.06, color = dcc,
             strokecolor = dc, strokewidth = 1, mediancolor = dc, whiskercolor = dc, show_outliers = false)
end
axislegend(ax,
    [PolyElement(color = orange, strokecolor = dark_orange, strokewidth = 1),
     PolyElement(color = violet, strokecolor = dark_violet, strokewidth = 1)],
    ["female", "male"], position = :rt, labelsize = 7, patchsize = (8, 8))
save(joinpath(out, "fig10_violin_asymmetric_age_by_target_sex.svg"), fig10)

# ============================================================================
# Fig 11: resting blood pressure density by target (comparison)
# ============================================================================
fig11 = Figure(size = (W, W))
ax = Axis(fig11[1, 1], aspect = 1, xlabel = "Resting blood pressure (mm Hg)", ylabel = "Density")
density!(ax, d0.trestbps, color = (orange, 0.35), strokecolor = orange, strokewidth = 2, label = "no disease")
density!(ax, d1.trestbps, color = (violet, 0.35), strokecolor = violet, strokewidth = 2, label = "heart disease")
axislegend(ax, position = :rt, labelsize = 7, patchsize = (8, 8))
save(joinpath(out, "fig11_density_trestbps_by_target.svg"), fig11)

# ============================================================================
# Fig 12: raincloud of cholesterol by target (cloud, box, rain), tall rain "fall"
# ============================================================================
bh = 0.08
fig12 = Figure(size = (W, 300))
ax = Axis(fig12[1, 1], xlabel = "Serum cholesterol (mg/dl)",
          yticks = ([2.0, 0.0], ["no disease", "heart disease"]))
for j in 1:2
    sub = j == 1 ? d0 : d1
    base = j == 1 ? 2.0 : 0.0
    fc = j == 1 ? orange : violet
    lc = j == 1 ? dark_orange : dark_violet
    lf = j == 1 ? light_orange : light_violet

    x = Float64.(sub.chol)
    h = 1.06 * std(x) * length(x)^(-1 / 5)
    g = collect(range(minimum(x) - 2h, maximum(x) + 2h, length = 160))
    k = vec(sum(exp.(-0.5 .* ((reshape(g, 1, :) .- reshape(x, :, 1)) ./ h) .^ 2), dims = 1)) ./ (length(x) * h * sqrt(2π))
    dn = 0.8 .* k ./ maximum(k)

    q = quantile(x, [0.25, 0.5, 0.75])
    iqr = q[3] - q[1]
    inside = x[(x .>= q[1] - 1.5 * iqr) .& (x .<= q[3] + 1.5 * iqr)]
    yc = base - 0.12

    band!(ax, g, fill(base, length(g)), base .+ dn, color = fc)
    lines!(ax, g, base .+ dn, color = lc, linewidth = 1.2)
    lines!(ax, [minimum(inside), q[1]], [yc, yc], color = lc, linewidth = 1.2)
    lines!(ax, [q[3], maximum(inside)], [yc, yc], color = lc, linewidth = 1.2)
    lines!(ax, [minimum(inside), minimum(inside)], [yc - bh / 2, yc + bh / 2], color = lc, linewidth = 1.2)
    lines!(ax, [maximum(inside), maximum(inside)], [yc - bh / 2, yc + bh / 2], color = lc, linewidth = 1.2)
    poly!(ax, Rect2f(q[1], yc - bh / 2, iqr, bh), color = lf, strokecolor = lc, strokewidth = 1)
    lines!(ax, [q[2], q[2]], [yc - bh / 2, yc + bh / 2], color = lc, linewidth = 2)

    # rain: spread vertically so the points fall in a column below the box
    scatter!(ax, x, base - 0.25 .- 0.5 .* rand(rng, length(x)), color = (fc, 0.8), markersize = 3)
end
ylims!(ax, -0.95, 2.95)
save(joinpath(out, "fig12_raincloud_chol_by_target.svg"), fig12)

# ============================================================================
# Fig 13: resting blood pressure vs cholesterol; color = target, marker = sex, size = age
# ============================================================================
minage = minimum(df.age)
agerange = maximum(df.age) - minimum(df.age)
fig13 = Figure(size = (W, W))
ax = Axis(fig13[1, 1], aspect = 1, xlabel = "Resting blood pressure (mm Hg)",
          ylabel = "Serum cholesterol (mg/dl)")
for t in 0:1, s in 0:1
    sub = df[(df.target .== t) .& (df.sex .== s), :]
    scatter!(ax, sub.trestbps, sub.chol,
             color = (t == 0 ? orange : violet, 0.7),
             marker = s == 0 ? :circle : :xcross,
             markersize = 6 .+ 6 .* (sub.age .- minage) ./ agerange,
             strokecolor = :black, strokewidth = 0.5)
end

age_ms = 6 .+ 6 .* ([30.0, 50.0, 70.0] .- minage) ./ agerange
color_els = [MarkerElement(color = orange, marker = :circle, markersize = 6),
             MarkerElement(color = violet, marker = :circle, markersize = 6)]
sex_els = [MarkerElement(color = :gray25, marker = :circle, markersize = 6),
           MarkerElement(color = :gray25, marker = :xcross, markersize = 6)]
age_els = [MarkerElement(color = :gray60, marker = :circle, markersize = ms / 2) for ms in age_ms]
Legend(fig13[1, 2],
    [color_els, sex_els, age_els],
    [["no disease", "heart disease"], ["female", "male"], ["30 years", "50 years", "70 years"]],
    ["Color: target", "Marker: sex", "Size: age"],
    halign = :left, labelsize = 5, titlesize = 5, patchsize = (6, 6))
save(joinpath(out, "fig13_scatter_multivariable_trestbps_chol.svg"), fig13)

# ============================================================================
# Fig 14: normalized parallel coordinates; faint individual lines,
# bold group means highlighted (one for no disease, one for heart disease)
# ============================================================================
Z = (X .- minimum(X, dims = 1)) ./ (maximum(X, dims = 1) .- minimum(X, dims = 1))
Z0 = Z[df.target .== 0, :]
Z1 = Z[df.target .== 1, :]
fig14 = Figure(size = (W, 280))
ax = Axis(fig14[1, 1], xticks = (1:5, q_names), ylabel = "Normalized value")
series!(ax, Z0, solid_color = (orange, 0.02))
series!(ax, Z1, solid_color = (violet, 0.02))
lines!(ax, 1:5, vec(mean(Z0, dims = 1)), color = :white, linewidth = 5)
lines!(ax, 1:5, vec(mean(Z1, dims = 1)), color = :white, linewidth = 5)
lines!(ax, 1:5, vec(mean(Z0, dims = 1)), color = orange, linewidth = 3)
lines!(ax, 1:5, vec(mean(Z1, dims = 1)), color = dark_violet, linewidth = 3)
axislegend(ax, [LineElement(color = dark_orange, linewidth = 3), LineElement(color = dark_violet, linewidth = 3)],
           ["no disease (mean)", "heart disease (mean)"], position = :rt, labelsize = 7)
save(joinpath(out, "fig14_parallel_coordinates_by_target.svg"), fig14)

# ============================================================================
# Fig 15: ridge plot of maximum heart rate by chest pain type
# Ridges peak at 1.8 row spacings and overlap the row above.
# Drawn top row first so lower ridges sit in front.
# ============================================================================
thal = Float64.(df.thalach)
pad = 0.05 * (maximum(thal) - minimum(thal))
grid = collect(range(minimum(thal) - pad, maximum(thal) + pad, length = 300))
ridge_cols = [light_orange, orange, violet, dark_violet]
fig15 = Figure(size = (W, 330))
ax = Axis(fig15[1, 1], xlabel = "Maximum heart rate (bpm)",
          yticks = (0:3, ["cp = 0", "cp = 1", "cp = 2", "cp = 3"]))
for k in 3:-1:0
    x = thal[df.cp .== k]
    h = 1.06 * std(x) * length(x)^(-1 / 5)
    d = vec(sum(exp.(-0.5 .* ((reshape(grid, 1, :) .- reshape(x, :, 1)) ./ h) .^ 2), dims = 1)) ./ (length(x) * h * sqrt(2π))
    d = 1.8 .* d ./ maximum(d)
    base = Float64(k)
    band!(ax, grid, fill(base, length(grid)), base .+ d, color = ridge_cols[k + 1])
    lines!(ax, grid, base .+ d, color = :white, linewidth = 1.5)
end
ylims!(ax, -0.1, 4.8)
save(joinpath(out, "fig15_ridge_thalach_by_chest_pain.svg"), fig15)

# ============================================================================
# Fig 16: hexbin, cholesterol vs maximum heart rate
# Plot area fixed to the same height as the colorbar
# ============================================================================
fig16 = Figure(size = (W, W))
ax = Axis(fig16[1, 1], width = plot_side, height = plot_side,
          xlabel = "Serum cholesterol (mg/dl)", ylabel = "Maximum heart rate (bpm)")
hb = hexbin!(ax, df.chol, df.thalach, bins = 25, colormap = [light_orange, orange, violet, dark_violet])
Colorbar(fig16[1, 2], hb, label = "Count per hexagon", height = plot_side, tellheight = false)
save(joinpath(out, "fig16_hexbin_chol_vs_thalach.svg"), fig16)

# ============================================================================
# Fig 17: 2D density of age vs ST depression, one panel per target
# ============================================================================
gx = collect(range(minimum(df.age) - 2, maximum(df.age) + 2, length = 120))
gy = collect(range(minimum(df.oldpeak) - 0.2, maximum(df.oldpeak) + 0.2, length = 120))
fig17 = Figure(size = (W, 240))
for t in 0:1
    sub = df[df.target .== t, :]
    xa = Float64.(sub.age)
    ya = Float64.(sub.oldpeak)
    na = length(xa)
    hx = 1.06 * std(xa) * na^(-1 / 6)
    hy = 1.06 * std(ya) * na^(-1 / 6)
    Kx = exp.(-0.5 .* ((reshape(gx, :, 1) .- reshape(xa, 1, :)) ./ hx) .^ 2)
    Ky = exp.(-0.5 .* ((reshape(gy, :, 1) .- reshape(ya, 1, :)) ./ hy) .^ 2)
    Z2 = Kx * Ky' ./ (na * 2π * hx * hy)
    cmap = t == 0 ? [light_orange, orange, dark_orange] : [light_violet, violet, dark_violet]
    ylab = t == 0 ? "ST Depression" : ""
    ax = Axis(fig17[1, t + 1], aspect = 1, xlabel = "Age", ylabel = ylab)
    contourf!(ax, gx, gy, Z2, levels = 8, colormap = cmap)
end
save(joinpath(out, "fig17_density2d_age_vs_oldpeak_by_target.svg"), fig17)