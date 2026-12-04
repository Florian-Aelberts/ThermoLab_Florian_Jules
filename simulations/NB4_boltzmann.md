#  NB 4: De Maxwell-Boltzmann snelheidsverdeling

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```

## Doelen
We hebben al gezien in het vorige werkblad dat de snelheid van de deeltjes en de temperatuur aan elkaar gerelateerd zijn. In dit werkblad gaan we dat verder bekijken.

Eerst nemen we alle delen over van de code die we opnieuw moeten gebruiken:
- class voor particles
- functies voor een lijst aan deeltjes

Daarna voegen we de code toe voor het bekijken van de dynamiek van de deeltjes:
- We kijken naar de verschillende richtingen
- We bepalen de kansverdeling van de snelheden van de deeltjes

Zie voor de verdere inhoudelijke achtergrond de [Feynman lectures on Physics](https://www.feynmanlectures.caltech.edu/I_40.html).
<!-- #endregion -->

## Laden van eerdere code

Eerst nemen we de pakketten van Python en de constanten voor de simulatie over. 

```python tags=["NB4_init_1"]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.optimize import curve_fit

BOX_SIZE_0 = 10                # Hoogte en lengte startvolume
N = 40                         # Aantal deeltjes
V_0 = 1                        # Startsnelheid van deeltjes
RADIUS = 0.3                   # Straal van moleculen
DT = 0.1 * RADIUS / V_0        # Tijdstap om geen botsing te missen
#Conversie schalen
MASS_SCALE = 4.8e-26           #massa van gemiddelde molecuul van lucht in kg
VELOCITY_SCALE = 4e2           # m/s
k = 1.380649e-23               # constante van Boltzmann in J/K
```

Dan maken we weer gebruik van de klasse voor het deeltje:

```python tags=["NB4_init_2"]
class ParticleClass:
    def __init__(self, m, v, r, R):
        """ maakt een deeltje (constructor) """
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R

    def update_position(self):
        """ verandert positie voor één tijdstap """
        self.r += self.v * DT 
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
    
def collide_detection(p1: ParticleClass, p2: ParticleClass) -> bool:
    """ Geeft TRUE als de deeltjes overlappen """
    return np.linalg.norm(p1.r - p2.r) < (p1.R + p2.R)


def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)
    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return
    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r
```

En we laten de deeltjes met de wanden botsen, zodat er sprake is van een druk en een temperatuur in een gesloten volume.

```python tags=["NB4_init_3"]
def box_collision(particle: ParticleClass):
    ''' botsing met harde wanden '''
    if abs(particle.r[0]) + particle.R > BOX_SIZE_0/2: 
        particle.v[0] = -particle.v[0]                                        # Omdraaien van de snelheid
        particle.r[0] = np.sign(particle.r[0]) * (BOX_SIZE_0/2 - particle.R)  # Zet terug net binnen box                 
    if abs(particle.r[1]) + particle.R > BOX_SIZE_0/2: 
        particle.v[1] = -particle.v[1]     
        particle.r[1] = np.sign(particle.r[1]) * (BOX_SIZE_0/2 - particle.R) 
```

## Functies aan een lijst van deeltjes

Waarbij we al deze functies uitvoeren en samennemen over een lijst met deeltjes:

```python tags=["NB4_init_4"]
def create_particles(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes  in lijst """
    particles.clear()
    for i in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))
        
def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])

def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst """
    for p in particles:
        box_collision(p)

def take_time_step(particles):
    """ zet tijdstap voor een lijst deeltjes en verwerk alle botsingen onderling en met wanden """
    for p in particles:
        p.update_position()
    handle_collisions(particles)
    handle_walls(particles)  
```

## Eerste simulatie ter controle

Zoals we inmiddels gewend zijn draaien we eerst een korte simulatie om te verifiëren of alle code correct is overgenomen:

```python tags=[]
particles = []
create_particles(particles)
for i in range(100):
    take_time_step(particles)

plt.figure()
plt.xlabel('x')
plt.ylabel('y')
plt.gca().set_aspect('equal')
plt.xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
plt.ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)

for p in particles:
    plt.plot(p.r[0], p.r[1], 'k.', ms=25)
    plt.arrow(p.r[0], p.r[1], p.v[0], p.v[1], 
              head_width=0.05, head_length=0.1, color='red')
plt.show()
```

## Equipartitiebeginsel

Dit beginsel is heel belangrijk voor de thermodynamica en stelt dat de energie in thermodynamisch evenwicht gelijk wordt verdeeld over de toegankelijke vrijheidsgraden. Laten we dit eerst verifiëren in onze simulatie.

```{exercise} 
:label: ex-boltzmann-1
Maak een alternatieve vorm van de functie `create_particles` die alle deeltjes een beginsnelheid `V_0` volledig in de verticale richting geeft. Laat de regel `particles.clear()` staan. Deze zorgt ervoor dat je de lijst eerst leegmaakt als je een nieuwe beginsituatie wilt creëren en de variabele al eerder is aangemaakt. 
```

```python tags=["NB4_uniform_particles"]
def create_uniform_particles(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes met uniforme snelheid in lijst """
    particles.clear()                   # lijst eerst leegmaken
    for i in range(N):
        vx = 0                          # geen snelheid in de x-richting
        vy = V_0                        # alle snelheid in de y-richting
        # willekeurige positie binnen de box
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))
```


```{exercise}
:label: ex-boltzmann-2
Creëer `N` deeltjes met deze functie en plot hiervan de kinetische energie in de $x-$ en de $y-$richting als functie van tijd. Neem zoveel tijdstappen als dat er in principe nodig zijn om de deeltjes twee keer de lengte van het volume af te laten leggen. 
```

```python tags=["NB4_numsteps"]
# aantal stappen om twee keer de lengte van de box af te leggen
def calculate_num_steps():
    return int(2 * BOX_SIZE_0 / (V_0 * DT))

particles = []
create_uniform_particles(particles)
num_steps = calculate_num_steps()

energy_x = []           # kinetische energie in de x-richting
energy_y = []           # kinetische energie in de y-richting
times = []

for i in range(num_steps):
    take_time_step(particles)
    # energie van alle deeltjes bij elkaar optellen
    energy_x.append(sum([0.5 * p.m * p.v[0]**2 for p in particles]))
    energy_y.append(sum([0.5 * p.m * p.v[1]**2 for p in particles]))
    times.append((i + 1) * DT)          # verstreken tijd

# beide energieen in een figuur plotten
plt.figure()
plt.xlabel(r'$t$ (a.u.)')
plt.ylabel(r'$E_{kin}$ (a.u.)')
plt.plot(times, energy_x, label='x-richting')
plt.plot(times, energy_y, label='y-richting')
plt.legend()
plt.show()
```

<!-- #region tags=[] -->
Aan het resultaat van je simulatie kan je zien dat de deeltjes zich inderdaad gedragen volgens equipartitiebeginsel. Afwijkingen van het gemiddelde zijn het gevolg van de statistiek en worden voor grotere aantallen deeltjes relatief kleiner. 
<!-- #endregion -->

<!-- #region tags=[] -->
## De snelheidsverdeling

In het vorige werkblad hebben we al gezien dat er een relatie is tussen de snelheid van de deeltjes en de temperatuur. Je kan hierdoor al vermoeden dat de snelheid van de deeltjes wordt gegeven door een verdeling die van de temperatuur afhangt. De vraag is dus of we deze functie kunnen vinden.  

Om de snelheidsverdeling van de deeltjes te bepalen kan je gebruik maken van de functie histogram van python. Laten we daarom een simulatie draaien waarin we vanuit een willekeurige beginsituatie 100 tijdstappen zetten en daarna de snelheidsverdeling plotten:
<!-- #endregion -->

```python
particles = []
num_steps = 100                         # aantal tijdstappen
create_uniform_particles(particles)
for i in range(num_steps):
    take_time_step(particles)

# snelheid (grootte) van elk deeltje
speeds = [np.linalg.norm(p.v) for p in particles]


# histogram van de snelheden
plt.figure()
plt.xlabel('Speed')
plt.ylabel('Count') #dit hoort niet count te zijn aangezien density = true. Ik laat het zo staan aangezien dit een gegeven is. Later heb ik het wel aangepast.

plt.hist(speeds, bins=10, fill='True', density=True)

plt.show()
```

### Voldoende statistiek

Als je de simulatie hierboven een aantal keer uitvoert, dan zal je zien dat de statistiek onvoldoende is om een reproduceerbaar antwoord te krijgen. We kunnen het aantal deeltjes toe laten nemen om meer statistiek te krijgen, maar dat kost heel veel rekenkracht. Het is een goedkopere oplossing om de statistiek te bepalen op verschillende momenten in de tijd en deze statistische resultaten te middelen. De onderstaand code laat de deeltjes 5000 tijdstappen zetten en noteert de snelheid van alle deeltjes op elke 250e tijdstap. Het histogram wordt dan bepaald door de snelheden bij elke $250^e$ tijdstap samen te nemen. 

Door de simulatie een aantal keer te draaien zie je dat de verdeling al een stuk stabieler wordt. 

```python tags=["NB4_init"]
particles = []
num_bins = 10
tot_counts = np.zeros(num_bins, dtype=float)    # hier tellen we alle histogrammen op

plt.figure()
plt.xlabel('Speed')
plt.ylabel('Count')

create_uniform_particles(particles)

for i in range(5000):
    take_time_step(particles)
    # elke 250e tijdstap de snelheden meten
    if i % 250 == 0:
        speeds = [np.linalg.norm(p.v) for p in particles]
        partial_counts, bins = np.histogram(speeds, bins=num_bins, density='True', range=[0,3*V_0])
        tot_counts += partial_counts

norm_counts = tot_counts / 20                   # gemiddelde over de 20 metingen
plt.stairs(norm_counts, bins, fill='True')
plt.show()
```

```{note} stairs vs histogram
In de vorige opdracht gebruikten we `plt.hist()` waar we nu `plt.stairs()` gebruiken. Het verschil is dat plt.stairs een voorgerekende histogram waarden als input neemt en deze weergeeft, terwijl plt.hist de histogramwaarden zelf berekent en vervolgens weergeeft.
```



### De mathematische vorm van de snelheidsverdeling

De meest algemene vorm van de snelheidsverdeling heeft de vorm $f_{2D}(\vec{v})$. Dat wil zeggen dat er bij elke unieke combinatie van $x$ en $y$-component van de snelheid een specifieke kans hoort. We weten echter al dat dit niet het geval kan zijn. De natuur heeft helemaal geen voorkeur voor richting en wij kunnen zelf kiezen hoe ons assenstelsel georiënteerd is. De kans is dus alleen afhankelijk van de modulus van de snelheid en onafhankelijk van de richting. We kunnen de verdeling daarom weergeven als $f_{2D}(v)$ (zonder pijl voor de vector). 

We kunnen de verdeling nog scherper definiëren door te stellen dat de componenten van de snelheid onderling onafhankelijk zijn. De functie $f_{2D}$ is daarom te splitsen in aparte functies voor de $x$ en $y$-richting. Combineren we dit met onze conclusie van de vorige paragraaf dan moet dus gelden dat we de functie kunnen splitsen in twee functies voor $x$ en $y$ die onderling precies hetzelfde zijn en ook hetzelfde als $f(v)$:

$$
    f_{2D}(v)=f(v_x)f(v_y)
$$


Laten we nu de snelheidsverdeling beschouwen langs een willekeurige richting $r$, die een lineaire combinatie van de $x$- en $y$-richting is. Omdat dit een deelverzameling is van de twee-dimensionale snelheidsverdeling moet bovenstaande relatie hiervoor nog steeds gelden. Om de vorm van deze functie te vinden stellen we nu een differentiaalvergelijking op door te differentiëren naar $v_x$:

$$
    \frac{d}{dv_x}f(v_r)=\frac{d}{dv_x}f(v_x)f(v_y)
$$

Om de linkerkant uit te werken, passen we de kettingregel toe:

$$
    \left(\frac{\partial f(v)}{\partial v_r}\right)\left(\frac{\partial v_r}{\partial v_x}\right)=f(v_y)\frac{df(v_x)}{dv_x}
$$

Met de Stelling van Pythagoras wordt dit:

$$
    \frac{v_x}{v_r}\left(\frac{\partial f(v_r)}{\partial v_r}\right)=f(v_y) \frac{df(v_x)}{dv_x}
$$


Om deze differentiaalvergelijking op te lossen willen we een scheiding van variabelen toepassen. Daarvoor willen we eerst af van de variabele $v_y$. Dat kan door de vergelijking te delen door $f(v_r)=f(v_x)f(v_y)$ en de $v_x$ naar de andere kant te brengen:

$$
    \frac{1}{v_r f(v_r)}\left(\frac{\partial f(v_r)}{\partial v_r}\right)=\frac{1}{v_x f(v_x)} \frac{df(v_x)}{dv_x}
$$


Je kan precies dezelfde redenering ook opzetten vanuit de $y$-coördinaat in plaats van de $x$-coördinaat. De termen die je hier gevonden hebt zijn daarmee functies van verschillende en onderling onafhankelijke variabelen die toch hetzelfde antwoord geven. Ze moeten daarom constant zijn. Die constante noemen we $-2\alpha$ omdat dit de formules verderop vereenvoudigt:

$$
    \frac{1}{v_r f(v_r)}\left(\frac{\partial f(v_r)}{\partial v_r}\right)=\frac{1}{v_x f(v_x)} \frac{df(v_x)}{dv_x}=\frac{1}{v_y f(v_y)} \frac{df(v_y)}{dv_y} = -2\alpha
$$


Misschien herken je hier al de vorm die $f(v_x)$ moet hebben om hieraan te voldoen, maar om dit makkelijker te maken, kunnen we de vergelijking een beetje herschrijven:

$$
    \frac{df(v_x)}{f(v_x)}=-2\alpha v_x dv_x
$$


We kunnen beide zijden nu rustig integreren, zodat de oplossing wordt gegeven door:

$$
    f(v_x)=A \exp\left(-\alpha v_x^2\right)
$$


Bij het vak Multivariabele Analyse zal je deze integraal ook tegenkomen. Daar wordt bewezen dat de integraal onder deze functie precies "1" is als (we zeggen ook wel: de functie is _genormaliseerd_):

$$
    A = \sqrt{\frac{\alpha}{\pi}}
$$


Om ook de waarde van $\alpha$ te bepalen, kunnen we nu eisen dat deze formule de juiste waarde moet geven voor het gemiddelde van het kwadraat van de snelheid in de $x$-richting:

$$
    \left< v_x^2 \right> = \frac{kT}{m} = \sqrt{\frac{\alpha}{\pi}} \int_{-\infty}^{\infty} v_x^2 \exp\left(-\alpha v_x^2\right)dv_x
$$


Partieel integreren levert op:

$$
    \alpha = \frac{m}{2kT},
$$

zodat de snelheidsverdeling voor twee dimensies uiteindelijk de vorm heeft:

$$
    f_{2D}(v_x,v_y)=f(v_x)f(v_y)=\frac{m}{2\pi kT} \exp\left( -\frac{m(v_x^2+v_y^2)}{2kT} \right)
$$


Om hieruit de snelheidsverdeling $f_{2D}(v)$ te bepalen, moeten we nog een extra stap nemen. Het aantal combinaties van $v_x$ en $v_y$ dat overeenkomt met de snelheid $v$ is namelijk afhankelijk van $v$. Dit wordt gegeven door de cirkelomtrek met middelpunt $(v_x=0,v_y=0)$ en straal $v$. Zodoende is de snelheidsverdeling voor de modus van de snelheid gegeven door:

$$
    f_{2D}(v)=\frac{mv}{kT} \exp\left( -\frac{mv^2}{2kT} \right)
$$


```{exercise}
:label: ex-boltzmann-3
Maak een fit van het histogram dat je hierboven hebt gemaakt en haal hieruit de temperatuur. LET OP: De variabele `bins` die hierboven is gebruikt, geeft de grenzen weer van de bins. Het aantal elementen in de array `norm_counts` bevat dus een element minder dan het array `bins`. Voor het fitten moet je gebruik maken van de centrale snelheidswaardes van de bins.  
```

```python tags=["NB4_maxwell2d"]
particles = []
num_bins = 20
tot_counts = np.zeros(num_bins, dtype=float)

create_uniform_particles(particles)

for i in range(5000):
    take_time_step(particles)
    # elke 250e tijdstap de snelheden meten
    if i % 250 == 0:
        speeds = [np.linalg.norm(p.v) for p in particles]
        partial_counts, bins = np.histogram(speeds, bins=num_bins, density='True', range=[0,3*V_0])
        tot_counts += partial_counts

norm_counts = tot_counts / 20           # gemiddelde over de 20 metingen

# Maxwell-Boltzmann verdeling in 2D, met a = m/(kT)
def maxwell2d(v,a):
    return a * v * np.exp(-a * v**2 / 2)

bin_centers = (bins[:-1] + bins[1:]) / 2        # midden van elke bin
popt, pcov = curve_fit(maxwell2d, bin_centers, norm_counts)
a = popt[0]                                     # gevonden waarde uit de fit
# temperatuur uit de fit in kelvin
T = particles[0].m * MASS_SCALE * VELOCITY_SCALE**2 / (a * k)

# verwachte temperatuur uit de beginsnelheid
T_verwacht = particles[0].m * MASS_SCALE * (V_0 * VELOCITY_SCALE)**2 / (2 * k)

print('T uit de fit =', T, "K")
print('T verwacht =', T_verwacht, "K")
print('a =', a)


# histogram en fit in een figuur
plt.figure()
plt.xlabel(r'$v$ (a.u.)')
plt.ylabel(r'$f_{2D}(v)$ (a.u.$^{-1}$)') #aangezien density=true is het niet count zoals boven wel wordt gedaan. 
plt.stairs(norm_counts, bins, fill=True, label='simulatie')
plt.plot(bin_centers, maxwell2d(bin_centers, a), 'r-', label='fit')
plt.legend()
plt.show()
```

```{exercise}
:label: ex-boltzmann-4
Controleer of de temperatuur van de verdeling klopt met je verwachting en overeenkomt met de constanten die je bovenaan hebt gekozen. Daarna kun je de opdracht pushen naar GitHub en een merge doen. Ga je voor excellent? Doe dan eerst onderstaande opdracht.
```


```{exercise} 🌶 Uitbreiding
:label: ex-boltzmann-5
We kunnen deze opdracht makkelijk uitbreiden door de deeltjes van verschillende massa's in de simulatie te stoppen:

- Pas de massa van de helft van de deeltjes aan zodat hun massa 4 keer zo groot is als die van de andere helft.
- Splits het snelheidshistogram in twee kleuren: voor elke massa een aparte kleur.
- Vind de juiste grootheid, zodat de twee histogrammen voor de verschillende massa's er hetzelfde uitzien en over elkaar vallen.
- Bedenk zelf een interessante uitbreiding.
```

```python tags=["NB4_excellent"]
def create_mixed_particles(particles):
    """ Deeltjes maken waarvan de helft 4 keer zo zwaar is """
    create_uniform_particles(particles)
    for i in range(int(N/2)):
        particles[i].m = 4.0            # eerste helft zwaarder maken

particles = []
speeds_light = []
speeds_heavy = []
create_mixed_particles(particles)

for i in range(5000):
    take_time_step(particles)
    # elke 250e stap meten, de eerste meting overslaan
    if i % 250 == 0 and i > 0:
        # snelheden per massa apart opslaan
        for p in particles:
            if p.m == 1.0:
                speeds_light.append(np.linalg.norm(p.v))
            else:
                speeds_heavy.append(np.linalg.norm(p.v))

# histogram van de snelheden, elke massa een eigen kleur
plt.figure()
plt.xlabel(r'$v$ (a.u.)')
plt.ylabel(r'Probability density (a.u.$^{-1}$)')
plt.hist(speeds_light, bins=20, range=[0, 4], density=True, alpha=0.5, label=r'$m = 1$')
plt.hist(speeds_heavy, bins=20, range=[0, 4], density=True, alpha=0.5, label=r'$m = 4$')
plt.legend()
plt.show()

# schalen met wortel m zodat de histogrammen over elkaar vallen
# beide massa's zitten in hetzelfde gas en hebben dus dezelfde temperatuur
# in de verdeling komen m en v samen voor als m*v^2 = (wortel(m)*v)^2
# dus een wortel verband
# zware deeltjes bewegen gemiddeld 2 keer zo langzaam, dit compenseren we hiermee
scaled_light = [v * np.sqrt(1.0) for v in speeds_light]
scaled_heavy = [v * np.sqrt(4.0) for v in speeds_heavy]

plt.figure()
plt.xlabel(r'$\sqrt{m}\,v$ (a.u.)')
plt.ylabel(r'Probability density (a.u.$^{-1}$)')
plt.hist(scaled_light, bins=20, range=[0, 5], density=True, alpha=0.5, label=r'$m = 1$')
plt.hist(scaled_heavy, bins=20, range=[0, 5], density=True, alpha=0.5, label=r'$m = 4$')
plt.legend()
plt.show()
```

```python
#eigen uitbreiding. 
# hier kijken we wat de beginsnelheid doet met de snelheidsverdeling
# voor V_0 = 1, 2 en 3 draaien we de simulatie en plotten we de histogrammen in een figuur
# de temperatuur gaat met V_0^2, dus bij hogere V_0 wordt de verdeling breder en lager
plt.figure()
plt.xlabel(r'$v$ (a.u.)')
plt.ylabel(r'Probability density (a.u.$^{-1}$)')

for V_0 in [1, 2, 3]:
    particles = []
    speeds = []
    create_uniform_particles(particles)
    for i in range(5000):
        take_time_step(particles)
        # elke 250e stap de snelheden toevoegen, eerste meting overslaan
        if i % 250 == 0 and i > 0:
            speeds += [np.linalg.norm(p.v) for p in particles]
    plt.hist(speeds, bins=20, range=[0, 6], density=True, alpha=0.5, label=r'$V_0$ = ' + str(V_0))

V_0 = 1             # beginsnelheid weer terugzetten
plt.legend()
plt.show()
```

```python

```

```python

```
