# NB 3: Druk, temperatuur en energie

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```

## Doelen

Om het gedrag van een gas beter te begrijpen moeten we de microscopische eigenschappen van ons model (zoals massa, snelheid, impuls en energie per deeltje) nu verbinden aan de macroscopische eigenschappen van het systeem (zoals druk en temperatuur). We gaan ons model dus uitbreiden met code om deze macroscopische eigenschappen te berekenen.

Eerst nemen we alle delen over van de code die we opnieuw moeten gebruiken:
- class voor particles
- functies voor detecteren botsingen
- toelichten van een snellere manier voor de simululatie.

Daarna voegen we de code toe voor de nieuwe macroscopische eigenschappen:
- een functie schrijven voor de temperatuur
- een functie schrijven voor de druk

En dan maken we een simulatie, controleren we de resultaten en verbeteren we eventueel de code. 

## Externe bronnen
Bij het maken van deze module kun je de Feynman lectures on Physics erg goed gebruiken. We bevelen aan:
- [The Kinetic Theory of Gases](https://www.feynmanlectures.caltech.edu/I_39.html) voor het afleiden van de druk, en het botsingsmodel.

## Laden van alle code die we al ontwikkeld hebben

Eerst roepen we de juiste pakketten van Python aan en bepalen we de waardes van de constanten van onze simulatie.
<!-- #endregion -->

```python tags=["NB3_init"]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

BOX_SIZE_0 = 10                # Hoogte en lengte startvolume
N = 40                         # Aantal deeltjes
V_0 = 1                        # Startsnelheid van deeltjes
RADIUS = 0.3                   # Straal van moleculen
DT = 0.1 * RADIUS / V_0        # Tijdstap om geen botsing te missen
# Omzettingsfactoren naar SI-eenheden
MASS_SCALE = 4.8e-26       # kg uitgegaan gemiddelde massa lucht molecuul
LENGTH_SCALE = 1.6e-9      # m
VELOCITY_SCALE = 4e2       # m/s
TIME_SCALE = LENGTH_SCALE / VELOCITY_SCALE  # s

```

<!-- #region tags=[] -->
De klasse voor de gasmoleculen en de functies voor hun onderlinge interactie:
<!-- #endregion -->

```python tags=["NB3_init"]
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
        #de np.dot() is in dit geval slomer dan zelf het "dot prodcut" bereken, aangezien het kleine vecotr is. Ik laat het zo staan want het is wel makkelijker leezbaarder
        return 1/2 * self.m * np.dot(self.v, self.v)
    
def collide_detection(p1: ParticleClass, p2: ParticleClass) -> bool:
    """ Geeft TRUE als de deeltjes overlappen """
    dx = p1.r[0] - p2.r[0]
    dy = p1.r[1] - p2.r[1]
    rr = p1.R + p2.R
    return  dx**2+dy**2 < rr**2 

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

<!-- #region tags=[] -->
Het volume met de 'oude' randvoorwaarden. Dit zijn niet de randvoorwaarden van het vorige werkblad, maar de randvoorwaarden die je eerder hebt gebruikt. Hierbij botsen de deeltjes elastisch met de wanden van het volume. 
<!-- #endregion -->

```python tags=["NB3_init"]
def box_collision(particle: ParticleClass):
    ''' botsing met harde wanden '''
    if abs(particle.r[0]) + particle.R > BOX_SIZE_0/2: 
        particle.v[0] = -particle.v[0]                                        # Omdraaien van de snelheid
        particle.r[0] = np.sign(particle.r[0]) * (BOX_SIZE_0/2 - particle.R)  # Zet terug net binnen box                 
    if abs(particle.r[1]) + particle.R > BOX_SIZE_0/2: 
        particle.v[1] = -particle.v[1]     
        particle.r[1] = np.sign(particle.r[1]) * (BOX_SIZE_0/2 - particle.R) 
```

<!-- #region tags=[] -->
Het uitvoeren en samennemen van deze functies over een lijst met deeltjes:
<!-- #endregion -->

```python tags=["NB3_init"]
def create_particles(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes  in lijst """
    particles.clear()
    for i in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))

# note dat deze handle_collisions functie anders is dan we gedaan in brownian motion
# controleer zelf welke van de twee functies sneller is (wat, zoals gezegd, sterk afhangt van het aantal deeltjes!)
# We beginnen j steeds één positie verder dan i, zodat elk paar deeltjes maar één keer wordt gecontroleerd.
# Dit houd in dat deze nieuwe versie(zeker voor hogere N) een stuk sneller is.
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

# de eigenlijke stappen in de simulatie
def take_time_step(particles):
    """ zet tijdstap voor een lijst deeltjes en verwerk alle botsingen onderling en met wanden """
    for p in particles:
        p.update_position()
    handle_collisions(particles)
    handle_walls(particles)  
 
```

<!-- #region tags=[] -->
Laten we controleren of de deeltjes gemaakt zijn en of ze allemaal een snelheid hebben:
<!-- #endregion -->

```python tags=[]
particles = []
create_particles(particles)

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
plt.plot(particles[0].r[0],particles[0].r[1], 'r.', ms=25)
plt.show()
```

<!-- #region tags=[] -->
We hebben het eerste deeltje rood gemaakt zodat je daadwerkelijk kunt zien dat deze beweegt.
<!-- #endregion -->

## Het draaien van een eerste simulatie ter controle

Laten we het eerst zo eenvoudig mogelijk maken en controleren of het lukt om honderd tijdstappen te zetten met de hierboven gedefinieerde functies. 
Als resultaat beperken we ons tot het plotten van de posities van de deeltjes en hun snelheden.

```python tags=[]

# doorlopen van de simulatie
for i in range(100):
    take_time_step(particles)

# plotten van de positie van de deeltjes en hun snelheid als vector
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
plt.plot(particles[0].r[0],particles[0].r[1], 'r.', ms=25)
plt.show()
```

## Temperatuur

Het boek behandelt de microscopische formules helemaal niet, maar de thermische energie van een gas is niets anders dan de statistisch gemiddelde kinetische energie van de deeltjes waaruit het gas bestaat. Nu is er van alles te zeggen over deze statistiek, maar voor nu gaan we daar even aan voorbij. Dat is onderwerp van het volgende werkblad.

De temperatuur wordt gegeven door:

$$
    \frac{f}{2}kT=\frac{1}{2}m\left<v^2\right>
$$

Hierbij is 

- $k$ de constante van Boltzmann ($1.380649\times10^{-23} \mathrm{ JK}^{-1}$)
- $f$ het aantal vrijheidsgraden (het aantal dimensies waarin het gas kan bewegen)
- $T$ de temperatuur (in $\mathrm{kelvin}$)
- $m$ de massa van de deeltjes (in $\mathrm{kg}$)
- $v$ de snelheid van de deeltjes (in $\mathrm{ms}^{-1}$)

```{exercise} Temperatuurfunctie
:label: ex-drukdremp-1

Schrijf een functie die de temperatuur van het gas in onze simulatie bepaalt:
```

```python tags=["NB3_tempfun"]
def temperature(particles) -> float:
    temp = 0.0
    v_avg = 0.0
    k = 1.380649e-23                    # constante van Boltzmann in J/K

    # gemiddelde van v^2 over alle deeltjes
    for p in particles:
        v_avg += np.dot(p.v, p.v) / len(particles)

    massa = particles[0].m * MASS_SCALE     # massa in kg
    snelheid = VELOCITY_SCALE               # omrekenen naar m/s

    # 2 vrijheidsgraden: kT = 1/2 * m * <v^2>
    temp = massa * v_avg * snelheid**2 / (2 * k)
    return temp
```

<!-- #region tags=[] -->
```{exercise} Temperatuurplot
:label: ex-druktemp-2

Gebruik deze functie om een simulatie te maken waarin je de temperatuur als functie van de tijdstap voor 100 tijdstappen plot.
```
<!-- #endregion -->

```python tags=["NB3_check_const_temp"]
particles = []
temperatures = np.zeros(100, dtype=float)       # lege array voor de temperatuur
times = np.arange(1, 101) * DT * TIME_SCALE     # tijd in seconden

create_particles(particles)
for i in range(100):
    take_time_step(particles)
    # vastleggen van temperatuur per tijdstap
    temperatures[i] = temperature(particles)

plt.figure()
plt.xlabel(r'$t$ (s)')
plt.ylabel(r'$T$ (K)')
# plotten van tijd tegen temperatuur
plt.plot(times, temperatures)
plt.show()
```

<!-- #region tags=[] -->
```{exercise}
:label: ex-druktemp-3

De assen moeten natuurlijk ook eenheden hebben.
In een vorige module heb je de vermenigvuldigingsfactoren en eenheden bij de constanten van deze simulatie bepaald.
- Breid de berekening uit, zodat de eenheden kloppen bij het model dat we probeerden weer te geven.
```
<!-- #endregion -->

## Druk

De druk van een gas is lastiger te berekenen dan de temperatuur.
Het is letterlijk de druk van de gasmoleculen tegen de wanden van het volume. 

$$ 
    P = \frac{F}{A} \stackrel{2D}{=} \frac{F}{l} = \frac{dp / dt}{l} \approx \frac{\Delta p}{l\Delta t} 
$$

Hierbij is:

- $P$ de druk (hoofdletter om te onderscheiden t.o.v. impuls)
- $A$ het oppervlak van de wand (voor de 3D situatie)
- $l$ de lengte van de wand (voor de 2D situatie)
- $p$ de impuls van het gasdeeltje

In de laatste stap hebben we de afgeleide vervangen door het verschil over een tijdstap, omdat die informatie makkelijk uit onze simulatie te halen is.
Om de druk op de wand te bepalen, moeten we dus de verandering van de impuls van de wand bepalen.
In het Nederlands wordt de verandering van impuls ook wel 'stoot' genoemd.
Onhandig is dat de Engelse term hiervoor 'impulse' is.

De wand in ons experiment staat natuurlijk stil, maar ook hier geldt de wet van behoud van impuls (let op: dit is de Nederlandse impuls, die in het Engels 'momentum' heet).
We kunnen dus kijken naar de verandering van impuls van de moleculen op het moment dat deze botsen met de wand.
Daarvoor maken we een nieuwe versie van de functie `handle_walls` die voor het afhandelen van deze botsing wordt aangeroepen.

We kiezen ervoor om de botsingen met de wanden hierbij te splitsen in twee functies: eentje voor de verticale wanden en een voor de horizontale wanden.
Dat lijkt nu nog wat overdreven, maar als het model straks verder wordt uitgebreid houdt dit de code het meest overzichtelijk.


```{note}
Let op het gebruik van variabelen en het gebied waarbinnen ze gelden (genaamd 'scope'). In de functie `handle_walls` wordt gebruik gemaakt van een variabele `p`. Deze variabele heeft alleen een waarde binnen de functie. Als je de variabele `p` buiten de functie `handle_walls` aanroept wordt daar een nieuw geheugenadres voor gereserveerd met een waarde die niet gerelateerd is met de waarde binnen de functie `handle_walls`. Als je wil dat die waarde buiten en binnen de functie dezelfde is, dan moet je dit aan Python uitleggen. Het benoemen van een variabele met het keyword `global` zorgt hiervoor.

Programmeurs proberen het aantal globale variabelen te reduceren tot een minimum. Bij grote programma's wordt het aantal variabelen namelijk snel onoverzichtelijk. We komen hier in een later werkblad op terug. 
```

```python tags=["NB3_init_ex4"]
impulse_outward = 0.0
pressure = 0.0

def top_down_collision(particle: ParticleClass):
    global impulse_outward
    if abs(particle.r[1]) + particle.R > BOX_SIZE_0 / 2:                       # bepaal of deeltje buiten de doos is
        particle.r[1] = np.sign(particle.r[1]) * (BOX_SIZE_0/2 - particle.R)   # zet deeltje terug in de doos
        impulse_outward += abs(particle.momentum[1]) * 2                       # impuls = 2x momentum
        particle.v[1] *= -1                                                    # spiegel de snelheid
    
def left_right_collision(particle: ParticleClass):
    global impulse_outward
    if abs(particle.r[0]) + particle.R > BOX_SIZE_0 / 2:
        particle.r[0] = np.sign(particle.r[0]) * (BOX_SIZE_0/2 - particle.R)
        impulse_outward += abs(particle.momentum[0]) * 2
        particle.v[0] *= -1
    
def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst en bepaling druk """
    global pressure, impulse_outward       # om pressure buiten de functie te kunnen gebruiken
    impulse_outward = 0.0
    for p in particles:
        left_right_collision(p)
        top_down_collision(p)
    pressure = (impulse_outward) / (4 * BOX_SIZE_0 * DT)  # omtrek volume is oppervlak (2D sim)

```

<!-- #region tags=[] -->
```{exercise}
:label: ex-druktemp-4
Maak nu een simulatie waarin je de druk als functie van de tijd toont gedurende 100 tijdstappen.

Je zal zien dat deze grafiek niet een mooie vlakke vorm zal hebben.
Wat zou je als verklaring hiervoor geven?
```


<!-- #endregion -->

```python tags=["NB3_plot_pres"]
particles = []
pressures = np.zeros(100, dtype=float)      # lege array voor de druk
times = np.linspace(1, 100, 100)            # tijdstappen 1 t/m 100


create_particles(particles)
for i in range(100):
    take_time_step(particles)
    pressures[i] = pressure                 # druk van deze tijdstap opslaan

# druk plotten als functie van de tijdstap
plt.figure()
plt.xlabel('Time [step]')
plt.ylabel('Pressure [a.u.]')

plt.plot(times, pressures, '-r')

plt.show()
```

<!-- #region tags=[] -->
## Verbeteren van code: middelen

De grafiek voor de druk bestaat uit een achtergrond op de waarde 0 en daarop een serie scherpe pieken.
Een piek komt overeen met een tijdstap waar er toevallig een atoom met de wanden botst.
Om deze grafiek meer constant te maken kunnen we het aantal deeltjes sterk verhogen door een veel groter volume te modelleren, maar dat kost ons veel meer rekenkracht.

```{exercise}
:label: ex-druktemp-5
Probeer bovenstaande simulatie uit te voeren met 400 deeltjes, vergeet niet je volume ook aan te passen (wat zou anders het gevolg zijn).

Klaar?
Zet je initiële waarden weer terug.
```
<!-- #endregion -->

```python tags=[]
#Initiele waardes aanpassen
N = 400                             # 10 keer zoveel deeltjes
BOX_SIZE_0 = 10 * np.sqrt(10)       # oppervlak ook 10 keer zo groot, dichtheid blijft gelijk

create_particles(particles)
for i in range(100):
    take_time_step(particles)
    pressures[i] = pressure         # druk opslaan

# druk plotten
plt.figure()
plt.xlabel('Time [step]')
plt.ylabel('Pressure [a.u.]')

plt.plot(times, pressures, '-r')

plt.show()

# Initiele waarden terugzetten
N = 40
BOX_SIZE_0 = 10
#gevolgen opdracht 5:
#als je het volume niet aanpast zal de dichtheid van deeltjes veel hoger zijn dan eerst en dus zal de gemiddlede druk ook hoger worden.
```

Een goedkoper alternatief bestaat uit het middelen van de druk over de tijd.
Fysisch is daar geen echte reden voor, maar ook meetinstrumenten in het laboratorium bepalen hun meetwaarde gedurende een tijdsinterval om hun ruis te verlagen. 

In de code doen we dit door de druk in de $i$-de tijdstap ($P_i$) niet volledig te laten bepalen door de druk tijdens de tijdstap waarin de simulatie plaatsvindt ($P$), maar door de druk in de vorige tijdstap ($P_{i-1}$) mee te nemen. 

$$ 
    P_{i} = \alpha * P + (1-\alpha) * P_{i-1}
$$

Door de factoren op deze manier netjes te kiezen, verandert de netto waarde voor de druk niet want voor $|\alpha| < 1$ geldt:

$$ 
    \sum_{i=0}^{\infty}(\alpha^k)(1-\alpha) =  \frac{1}{1-\alpha}(1-\alpha) = 1 
$$ (int_norm)

Merk op dat een waarde $\alpha=1$ ons weer terugbrengt bij een simulatie voor de druk zonder exponentieel voortschrijdend gemiddelde.
Daarbij, kleine waarden voor $\alpha$ (0.01-0.1) leveren sterke demping op.
Het signaal wordt 'smooth' maar reageert traag op veranderingen in de echte druk. 
Voor grotere waarden voor $\alpha$ geldt dat er weinig demping is.

```python
def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst en gemiddeld bepaling druk """
    global pressure, impulse_outward       # om pressure buiten de functie te kunnen gebruiken
    impulse_outward = 0.0
    for p in particles:
        left_right_collision(p)
        top_down_collision(p)    
    alpha = 0.1
    pressure = alpha * impulse_outward / (4 * BOX_SIZE_0 * DT) + (1-alpha) * pressure # omtrek volume is oppervlak (2D sim)
```

```{exercise}
Kopieer nu je code voor de simulatie waarin je de druk als functie van de tijd hebt geplot naar onderstaand veld en voer de simulatie nogmaals uit met de nieuwe definitie voor de functie `handle_walls`.
```

```python
particles = []
N_steps = 500                               # meer stappen om de middeling te zien
pressures = np.zeros(N_steps, dtype=float)

times = np.linspace(1, N_steps, N_steps)

create_particles(particles)

# Beginwaarde van de druk
pressure = 0.0

for i in range(N_steps):
    take_time_step(particles)
    pressures[i] = pressure                 # gemiddelde druk opslaan

# druk plotten als functie van de tijdstap
plt.figure()
plt.xlabel('Time [step]')
plt.ylabel('Pressure [a.u.]')

plt.plot(times, pressures, '-r')

plt.show()
```

Met de middeling kun je beter zien wat de gemiddelde waarde voor de druk in dit systeem is. Als dit voor jouw simulatie lastig is kan je de factor `alpha` aanpassen in de functie 'handle_walls`, zodat je over een langere periode het gemiddelde neemt. Hou daarbij wel rekening met de eis in [bovenstaande formule](int_norm)

```{exercise}
:label: ex-druktemp-7
We kunnen de gevonden druk nu wel uitdrukken in SI-eenheden met behulp van de voorfactoren die we voor de constanten hebben gevonden, maar daar komt niet de 10 bar uit van de fietsband die we wilden modelleren. Verklaar waardoor dit komt.
```

```{solution} ex-druktemp-7
Dat de druk niet op 10 bar uitkomt, komt doordat ons model een versimpeling van de werkelijkheid is. We werken maar met een beperkt aantal deeltjes, de eigenschappen daarvan zijn geschat en ook de omrekenfactoren zijn niet exact. Daarom komt de berekende druk niet helemaal overeen met die in een echte fietsband
```


```{exercise}
:label: ex-druktemp-8

De techniek die we hierboven hebben toegepast wordt *exponentieel voortschrijdend gemiddelde* genoemd.
Leg op basis van de vormen die je ziet en de bijbehorende wiskunde uit dat dit een logische naamgeving is.
```

```{solution} ex-druktemp-8
Het heet een exponentieel voortschrijdend gemiddelde omdat het gemiddelde bij elke tijdstap opnieuw wordt berekend uit de nieuwe drukwaarde en het vorige gemiddelde. Oude drukwaarden tellen daardoor steeds minder mee, want hun invloed neemt exponentieel af. Zo worden de schommelingen in de druk gedempt en krijg je een vloeiendere grafiek. De naam past dus goed: het gemiddelde schuift met de tijd mee en hoe ouder een meting is, hoe minder die nog uitmaakt.
```


Om te voorspellen welke waarde de druk hier dan wel krijgt, moeten we de formule verder ontwikkelen. We hebben al gezien dat de druk ten gevolge van de stoot op de wand werd gegeven door:

$$
    P = \frac{\Delta p}{l\Delta t} = \frac{2mv_x}{l\Delta t}
$$

We moeten dit natuurlijk over alle deeltjes sommeren, maar ook bepalen hoe vaak een deeltje in de tijd meedoet. De $\Delta t$ in bovenstaande formule wordt dan de tijd tussen twee botsingen voor een enkel deeltje (=$2l/v_x$). Dan is de druk voor alle deeltjes samen:

$$
    \left< P \right> = \sum_{i=1}^N \frac{2m_iv_{x,i}}{l\Delta t} = \sum_{i=1}^{N} \frac{2mv_{x,i}}{l (2l/v_{x,i})} = \frac{m}{l^2} \sum_{i=1}^{N} v_{x,i}^2 = \frac{mN}{A} \left< v_x^2\right>
$$

Omdat het systeem geen voorkeur heeft voor snelheden in de $x$ of de $y$-richting kunnen we stellen dat $\left< v_x^2 \right> = \left< v_y^2 \right> $, zodat in twee dimensies geldt dat $\left< v_x^2 \right> = \frac{1}{2} \left< v^2 \right>$. Daarmee moet de waarde voor de druk dus gelijk zijn aan:

$$
    \left< P \right> = \frac{mN}{A} \frac{\left< v^2\right>}{2}
$$ (2d_pressure)


```{exercise} 
:label: ex-druktemp9a

Controleer of je uitkomst overeenkomt met de theorie en verifieer hiermee de code.
```

```python
# Gemiddelde kwadratische snelheid berekenen
v_avg = 0.0
for p in particles:
    v_avg += np.dot(p.v, p.v) / len(particles)

# Omzetten naar SI-eenheden
massa = particles[0].m * MASS_SCALE
snelheid = v_avg * VELOCITY_SCALE**2
oppervlak = (BOX_SIZE_0 * LENGTH_SCALE)**2

# Theoretische druk berekenen
druk_theory = massa * len(particles) * snelheid / (2 * oppervlak)

# Gemiddelde druk uit de simulatie omzetten naar Pascal(eigelijk N/m want niet 3d)
druk_simulatie = np.mean(pressures) * MASS_SCALE * VELOCITY_SCALE / (LENGTH_SCALE * TIME_SCALE)

print('Theoretische druk:', druk_theory, 'N/m')
print('Gemiddelde druk simulatie:', druk_simulatie, 'N/m')
print(f'Het procentuele verschil is {abs(druk_theory - druk_simulatie) / druk_theory * 100:.1f}%. De theoretische druk en de simulatie komen dus overeen.')
```

In [de formule voor de tweedimensionale druk](2d_pressure) kan je de structuur van de ideale gaswet herkennen. 

```{exercise}
:label: ex-druktemp9b

Herleid dezelfde formule af voor het driedimensionale geval. Laat zien welke relatie er geldt tussen de constanten voor het macroscopische (thermodynamische) model en het microscopische (mechanische) model.
```


```{solution} ex-druktemp9b
Geef hier de relatie tussen de constanten...

P = (N * m / (3 * V)) * <v^2>

De gemiddelde kinetische energie van één deeltje is:

<E_k> = 1/2 * m * <v^2> = 3/2 * k_B * T

Hieruit volgt:

m * <v^2> = 3 * k_B * T

Invullen in de drukformule geeft:

P = (N / (3 * V)) * 3 * k_B * T

P * V = N * k_B * T

ideale gaswet is:

P * V = n * R * T

Omdat N = n * N_A geldt:

R = N_A * k_B

```


```{exercise}
:label: ex-druktemp-12
Push je werk naar GitHub, en merge een van de twee branches naar main. Ga je voor excellent? Doe dan eerst onderstaande opdracht ook.
```


```{exercise} 🌶 Uitbreiding
:label: ex-druktemp-13
Je ziet dat de druk een statistisch bepaalde grootheid is die met de tijd varieert. Het is interessant om dit te onderzoeken.

- Maak een histogram van de drukwaardes die je meet gedurende een simulatie.
- Maak de lengte van de simulatie lang genoeg zodat dit histogram op het oog voldoende reproduceert.
- Bepaal de breedte van de verdeling van drukwaardes met een eigen gekozen definitie.
- Verhoog het aantal deeltjes met een factor twee en herhaal je berekening.
- Schat hieruit de statistische variatie in de druk bij een volume met $10^{23}$ deeltjes.


```python

```

```python
# Simulatie met 40 deeltjes
N = 40
particles = []
pressures_40 = np.zeros(10000)          # lange simulatie voor een goed histogram

create_particles(particles)

for i in range(len(pressures_40)):
    take_time_step(particles)
    pressures_40[i] = pressure

breedte_40 = np.std(pressures_40)       # breedte = standaarddeviatie
gemiddelde_40 = np.mean(pressures_40)

# Histogram maken voor 40 deeltjes
plt.figure()
plt.hist(pressures_40, bins=30)
plt.xlabel('Druk')
plt.ylabel('Aantal metingen')
plt.title('Drukverdeling bij 40 deeltjes')
plt.show()


# Simulatie met 80 deeltjes
N = 80
particles = []
pressures_80 = np.zeros(10000)

create_particles(particles)

for i in range(len(pressures_80)):
    take_time_step(particles)
    pressures_80[i] = pressure

breedte_80 = np.std(pressures_80)
gemiddelde_80 = np.mean(pressures_80)

# Histogram maken voor 80 deeltjes
plt.figure()
plt.hist(pressures_80, bins=30)
plt.xlabel('Druk')
plt.ylabel('Aantal metingen')
plt.title('Drukverdeling bij 80 deeltjes')
plt.show()


# De relatieve variatie berekenen
variatie_40 = breedte_40 / gemiddelde_40        # breedte gedeeld door gemiddelde
variatie_80 = breedte_80 / gemiddelde_80

# Bij meer deeltjes wordt de relatieve variatie ongeveer kleiner met 1 / sqrt(N).
# Daarom kunnen we de meting bij 80 deeltjes gebruiken om een schatting te maken
# voor 10^23 deeltjes. We schalen de variatie met sqrt(80 / 10^23).

variatie_1023 = variatie_80 * np.sqrt(80 / 10**23)

print(f'Relatieve variatie bij 40 deeltjes: {variatie_40:.4f}')
print(f'Relatieve variatie bij 80 deeltjes: {variatie_80:.4f}')
print(f'Geschatte relatieve variatie bij 10^23 deeltjes: {variatie_1023:.2e}')
N = 40 # zet het aantal deeltjes weer terug op 40
```

```python



```

```python

```
