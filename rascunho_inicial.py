import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import numpy as np

    return (np,)


@app.cell
def _(np):
    np.random.seed(42)
    return


@app.cell
def _(np):
    R = 6371.0
    v = np.random.randn(3)
    x_real = R * v/np.linalg.norm(v)
    b_real = 3
    print(rf'Pont x_real dado pelas seguiuntes coordenadas: {x_real} distancia ate o centro da terra: {np.linalg.norm(x_real):.2f} km.')
    print('Logo, x eh um ponto sobre a superficie terrestre.')
    return b_real, x_real


@app.cell
def _(np, x_real):
    def generate_satelites_pos(R, e, x):
        """
            Se a orbita dos satelites de GPS fosse uma circunferencia exata ela teria raio 25.560 km (a), a excentricidade 
            (medida que indica o quanto uma órbita se afasta de um círculo perfeito). Assim, a distância máxima (r_a) seria dada por: 
            r_a = a*(1 + e_max) e a distância minima (r_p) seria: r_a = a*(1 - e_max).
        """
        s = []
        for _ in np.random.uniform(R*(1-e), R*(1+e), 4): #retorna tres valores aleatorios entre o apogeu (distancia maxima) e o perigen (distancia minima)
            teste = True
            while(teste):
                tmp = np.random.randn(3) 
                tmp = _ * tmp / np.linalg.norm(tmp)
                if((tmp - x) @ (x) > 0):
                    s.append(tmp)
                    teste = False
        return np.array(s)

    R_satelite =  26560 #semieixo maior: o raio que a órbita do satelite teria se fosse uma circunferência perfeita
    e_max = 0.02 #medida que indica o quanto uma órbita se afasta de um círculo perfeito
    s = generate_satelites_pos(R_satelite, e_max, x_real)
    s
    return (s,)


@app.cell
def _(np):
    sigma = 0.002
    E = np.random.normal(0, sigma, size=4)
    E
    return (E,)


@app.cell
def _(E, b_real, np, s, x_real):
    def generate_dis_measure(s, x_real, b_real, E):
        ro = []
        for i, si  in enumerate(s):
            ro.append((np.linalg.norm(x_real - si) + b_real + E[i]))
        return np.array(ro)

    ro = generate_dis_measure(s, x_real, b_real, E)
    return (ro,)


@app.cell
def _(np, ro, s):
    def montar_sistema_linear(s, ro, x_est, b_est):
        di = s - x_est
        dist = np.linalg.norm(di, axis=1)
        ro_i = dist + b_est
        u = di / dist[:, np.newaxis]
        G = np.column_stack([-u, np.ones(u.shape[0])])
        r = ro - ro_i
        return (G, r)

    x_est = np.zeros(3)
    b_est = 0.0
    montar_sistema_linear(s, ro, x_est, b_est)
    return b_est, montar_sistema_linear, x_est


@app.cell
def _(b_est, montar_sistema_linear, np, ro, s, x_est, x_real):
    def gauss_newton(s, ro, x_est, b_est, max_iter=20, tol=1e-9):
        for i in range(max_iter):
            G, r = montar_sistema_linear(s, ro, x_est, b_est)
            delta, _, _, _ = np.linalg.lstsq(G, r, rcond=None)
            print(delta)
            x_est = x_est + delta[:3]
            b_est = b_est + delta[3]
            if(np.linalg.norm(delta) < tol):
                return(x_est, b_est)
        return(x_est, b_est)
    print(gauss_newton(s, ro, x_est, b_est)[0], x_real)
    return


if __name__ == "__main__":
    app.run()
