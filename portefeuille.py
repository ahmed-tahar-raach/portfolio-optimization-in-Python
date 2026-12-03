"""
Gestion & Optimisation du Portefeuille (modèle de Markowitz)
------------------------------------------------------------
- Rendements, volatilités, matrice de covariance
- Portefeuille à variance minimale
- Portefeuille à ratio de Sharpe maximal (portefeuille tangent)
- Frontière efficiente
- Simulation de Monte-Carlo
- Graphiques

Utilisation :
    python portefeuille.py                 # données simulées (graine fixe)
    python portefeuille.py prix.csv        # CSV : colonne Date + une colonne de prix par actif
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

JOURS = 252          # jours de bourse par an
RF = 0.03            # taux sans risque annuel
SEED = 42


# ------------------------------------------------------------------ données
def donnees_simulees(n_jours=1000):
    """Génère des prix journaliers simulés pour 5 actifs corrélés."""
    rng = np.random.default_rng(SEED)
    actifs = ["Actions_A", "Actions_B", "Techno", "Obligations", "Or"]
    mu = np.array([0.10, 0.08, 0.14, 0.04, 0.06])      # rendements annuels
    vol = np.array([0.18, 0.15, 0.28, 0.06, 0.16])     # volatilités annuelles
    corr = np.array([
        [1.00, 0.70, 0.65, 0.10, 0.05],
        [0.70, 1.00, 0.55, 0.15, 0.10],
        [0.65, 0.55, 1.00, 0.00, 0.00],
        [0.10, 0.15, 0.00, 1.00, 0.20],
        [0.05, 0.10, 0.00, 0.20, 1.00],
    ])
    cov = np.outer(vol, vol) * corr
    r = rng.multivariate_normal(mu / JOURS, cov / JOURS, size=n_jours)
    prix = 100 * np.exp(np.cumsum(r, axis=0))
    dates = pd.bdate_range("2022-01-03", periods=n_jours)
    return pd.DataFrame(prix, index=dates, columns=actifs)


def charger_prix(chemin):
    return pd.read_csv(chemin, index_col=0, parse_dates=True).dropna()


# ------------------------------------------------------------------ outils
def stats_portefeuille(w, mu, cov, rf=RF):
    rend = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    sharpe = (rend - rf) / vol
    return rend, vol, sharpe


def optimiser(fonction, n, contraintes_extra=()):
    """Minimise `fonction(w)` avec sum(w)=1 et 0 <= w <= 1 (pas de vente à découvert)."""
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}, *contraintes_extra]
    res = minimize(fonction, np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0, 1)] * n, constraints=cons)
    return res.x


def variance_minimale(mu, cov):
    return optimiser(lambda w: w @ cov @ w, len(mu))


def sharpe_maximal(mu, cov, rf=RF):
    return optimiser(lambda w: -stats_portefeuille(w, mu, cov, rf)[2], len(mu))


def frontiere_efficiente(mu, cov, n_points=40):
    """Pour chaque rendement cible, minimise la volatilité."""
    w_min = variance_minimale(mu, cov)
    r_min = w_min @ mu
    cibles = np.linspace(r_min, mu.max(), n_points)
    pts = []
    for c in cibles:
        w = optimiser(lambda w: w @ cov @ w, len(mu),
                      [{"type": "eq", "fun": lambda w, c=c: w @ mu - c}])
        pts.append((np.sqrt(w @ cov @ w), c))
    return np.array(pts)


def monte_carlo(mu, cov, n=20000, rf=RF):
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(len(mu)), size=n)
    rend = W @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    return W, rend, vol, (rend - rf) / vol


# ------------------------------------------------------------------ programme
def main():
    prix = charger_prix(sys.argv[1]) if len(sys.argv) > 1 else donnees_simulees()
    actifs = list(prix.columns)
    rend_j = prix.pct_change().dropna()
    mu = rend_j.mean().values * JOURS
    cov = rend_j.cov().values * JOURS
    vol = np.sqrt(np.diag(cov))

    print("=== Statistiques annualisées ===")
    print(pd.DataFrame({"Rendement": mu, "Volatilité": vol,
                        "Sharpe": (mu - RF) / vol}, index=actifs).round(4))
    print("\n=== Matrice de corrélation ===")
    print(rend_j.corr().round(2))

    w_mv = variance_minimale(mu, cov)
    w_ms = sharpe_maximal(mu, cov)
    w_eq = np.full(len(mu), 1 / len(mu))

    portefeuilles = {"Équipondéré": w_eq,
                     "Variance minimale": w_mv,
                     "Sharpe maximal": w_ms}
    print("\n=== Allocations (%) ===")
    print((pd.DataFrame(portefeuilles, index=actifs) * 100).round(2))

    print("\n=== Performance des portefeuilles ===")
    lignes = {k: stats_portefeuille(w, mu, cov) for k, w in portefeuilles.items()}
    print(pd.DataFrame(lignes, index=["Rendement", "Volatilité", "Sharpe"]).T.round(4))

    front = frontiere_efficiente(mu, cov)
    W, r_mc, v_mc, s_mc = monte_carlo(mu, cov)

    # --- graphique 1 : frontière efficiente
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(v_mc, r_mc, c=s_mc, cmap="viridis", s=4, alpha=0.6)
    plt.colorbar(sc, label="Ratio de Sharpe")
    ax.plot(front[:, 0], front[:, 1], "r-", lw=2.5, label="Frontière efficiente")
    ax.scatter(vol, mu, marker="D", c="black", s=45, label="Actifs seuls")
    for a, x, y in zip(actifs, vol, mu):
        ax.annotate(a, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    for nom, w, mk, col in [("Variance minimale", w_mv, "*", "blue"),
                            ("Sharpe maximal", w_ms, "*", "red")]:
        r, v, _ = stats_portefeuille(w, mu, cov)
        ax.scatter(v, r, marker=mk, c=col, s=300, edgecolors="k", label=nom, zorder=5)
    ax.set_xlabel("Volatilité annuelle")
    ax.set_ylabel("Rendement annuel")
    ax.set_title("Frontière efficiente de Markowitz")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("frontiere_efficiente.png", dpi=150)
    plt.close(fig)

    # --- graphique 2 : allocations
    df = pd.DataFrame(portefeuilles, index=actifs).T * 100
    ax = df.plot(kind="bar", stacked=True, figsize=(8, 5), colormap="tab20c")
    ax.set_ylabel("Poids (%)")
    ax.set_title("Allocation des portefeuilles")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("allocation.png", dpi=150)
    plt.close()

    # --- graphique 3 : évolution des prix (base 100)
    ax = (prix / prix.iloc[0] * 100).plot(figsize=(8, 4.5), lw=1)
    ax.set_title("Évolution des prix (base 100)")
    ax.set_ylabel("Valeur")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("prix.png", dpi=150)
    plt.close()

    print("\nGraphiques enregistrés : frontiere_efficiente.png, allocation.png, prix.png")
    return dict(actifs=actifs, mu=mu, vol=vol, cov=cov, corr=rend_j.corr().values,
                portefeuilles=portefeuilles, perf=lignes)


if __name__ == "__main__":
    main()
