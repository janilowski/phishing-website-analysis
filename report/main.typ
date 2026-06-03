#set document(title: "Klasyfikacja stron phishingowych")
#set text(lang: "pl", font: "New Computer Modern", size: 11pt)
#set page(margin: 2.5cm)

= Klasyfikacja stron phishingowych

Jan Iłowski \
Statystyka w sztucznej inteligencji i analizie danych

== Wprowadzenie

Phishing polega na tworzeniu stron, które mają skłonić użytkownika do ujawnienia
danych lub wykonania niekorzystnej czynności. Problem jest istotny, ponieważ
dotyczy codziennych usług internetowych: logowania, płatności, bankowości i
komunikacji z instytucjami.

Celem projektu jest zbudowanie i porównanie modeli klasyfikujących strony
internetowe na trzy klasy: phishingowe, podejrzane oraz legalne. Zmienną
przewidywaną jest `Result`. Predyktorami jest dziewięć cech opisujących własności
strony, między innymi stan SSL, długość adresu URL, ruch w sieci, wiek domeny
oraz obecność adresu IP w URL.

Analiza wykorzystuje zbiór Website Phishing z repozytorium UCI Machine Learning
Repository. Zbiór zawiera 1353 obserwacje i nie zawiera braków danych. Wszystkie
cechy mają prostą postać kodów liczbowych, najczęściej `-1`, `0` i `1`. Wartości
te odpowiadają stanom opisanym w dokumentacji zbioru, takim jak phishingowy,
podejrzany i legalny. W projekcie traktuję te zmienne jako cechy dyskretne, a
nie jako pomiary ciągłe.

W pracy porównane zostaną metody omawiane na zajęciach, w tym regresja
logistyczna, LDA, QDA, k najbliższych sąsiadów, naiwny klasyfikator Bayesa,
drzewa decyzyjne, lasy losowe oraz boosting. Modele będą oceniane nie tylko
przez dokładność, ale także przez miary uwzględniające niezbalansowanie klas,
takie jak balanced accuracy, macro F1 oraz wyniki dla poszczególnych klas.

== Plan dalszej analizy

W kolejnych częściach raportu zostaną opisane: eksploracyjna analiza danych,
przetwarzanie wstępne, sprawdzenie założeń modeli, wyniki klasyfikacji,
porównanie modeli oraz końcowe wnioski.

== Eksploracyjna analiza danych

Zbiór zawiera 1353 obserwacje. Klasa phishingowa ma 702 obserwacje, klasa
legalna 548 obserwacji, a klasa podejrzana 103 obserwacje. Dane nie są więc
równo zbalansowane. Najmniejsza klasa jest istotna, ponieważ część prostych miar,
na przykład sama dokładność, może słabo opisywać jakość klasyfikacji tej klasy.

#figure(
  image("../outputs/figures/class_balance.svg", width: 80%),
  caption: [Liczebność klas zmiennej `Result`.],
)

Wszystkie predyktory są dyskretne i mają po dwa lub trzy możliwe poziomy. Nie ma
braków danych, dlatego na tym etapie nie jest potrzebna imputacja. Wykresy
rozkładów pokazują, że część cech ma wyraźnie różne rozkłady w klasach. Dotyczy
to zwłaszcza `SFH`, `SSLfinal_State` oraz `popUpWindow`.

#figure(
  image("../outputs/figures/feature_distributions_by_class.svg", width: 100%),
  caption: [Rozkłady wartości cech z podziałem na klasy.],
)

Do wstępnej oceny zależności między cechami użyto współczynnika Cramera V. Jest
to miara zależności dla zmiennych kategorycznych. Najsilniejszy związek ze
zmienną celu mają `SFH`, `SSLfinal_State` i `popUpWindow`. Słabszy związek ma
`having_IP_Address`, co nie oznacza, że cecha jest bezużyteczna, ale sugeruje, że
samodzielnie wnosi mniej informacji niż główne cechy.

#figure(
  image("../outputs/figures/feature_association_heatmap.svg", width: 95%),
  caption: [Zależności między cechami mierzone współczynnikiem Cramera V.],
)

== Przetwarzanie wstępne

Zbiór nie wymagał usuwania braków danych ani imputacji, ponieważ wszystkie
obserwacje mają komplet wartości. Nie usunięto też żadnej cechy przed etapem
modelowania. Cechy mają małą liczbę poziomów, więc ich reprezentacja zależy od
typu modelu.

Dane podzielono na zbiór treningowy i testowy w proporcji 80/20. Użyto podziału
stratyfikowanego, aby zachować podobny udział klas w obu częściach danych. Zbiór
treningowy zawiera 1082 obserwacje, a zbiór testowy 271 obserwacji. W zbiorze
testowym znalazło się 140 stron phishingowych, 21 podejrzanych i 110 legalnych.

W dalszej analizie stosowane są dwa warianty reprezentacji cech. Pierwszy
pozostawia oryginalne kody stanów i ma 9 kolumn. Jest używany tam, gdzie taka
interpretacja jest wystarczająca, na przykład w drzewach lub jako prosty wariant
dla regresji logistycznej. Drugi wariant używa kodowania one-hot wszystkich
poziomów cech i ma 25 kolumn. Jest przeznaczony głównie dla metod opartych na
odległości oraz jako kontrola wpływu arbitralnego kodowania `-1`, `0`, `1`.

Wszystkie transformacje będą wykonywane wewnątrz pipeline'ów uczonych wyłącznie
na zbiorze treningowym. Ogranicza to ryzyko wycieku informacji ze zbioru
testowego do procesu dopasowania modeli.

== Pierwsze modele klasyfikacyjne

W pierwszym etapie porównano modele bazowe, regresję logistyczną oraz klasyczne
klasyfikatory omawiane na zajęciach. Wszystkie modele oceniono w tym samym
podziale danych. Do wyboru i porównania użyto dokładności, balanced accuracy oraz
macro F1. Ostatnia z tych miar jest ważna w tym zbiorze, ponieważ klasa
podejrzana jest mniej liczna od pozostałych.

=== Modele bazowe

Modele bazowe nie wykorzystują rzeczywistej zależności między cechami i klasą.
Pierwszy z nich zawsze przewiduje najczęstszą klasę, czyli phishing. Drugi losuje
klasy zgodnie z ich rozkładem w zbiorze treningowym. Ich rola jest kontrolna:
pokazują, jaki wynik można uzyskać bez właściwego modelowania.

Model większościowy osiągnął dokładność 0.517, ale macro F1 tylko 0.227. Wynik
ten pokazuje, że sama dokładność jest myląca: model poprawnie rozpoznaje tylko
klasę phishingową i całkowicie pomija klasy podejrzane oraz legalne. Losowy model
stratyfikowany osiągnął macro F1 równe 0.329.

=== Regresja logistyczna

Regresja logistyczna modeluje prawdopodobieństwa klas przez liniową kombinację
cech. W analizie użyto dwóch wariantów. Pierwszy pozostawia oryginalne kody
cech. Drugi używa kodowania one-hot oraz dobiera siłę regularizacji na podstawie
walidacji krzyżowej.

Założenie liniowego wpływu cech na logarytm szans jest uproszczeniem. Dlatego
wariant one-hot jest istotny: nie wymusza, aby odległość między `-1` i `0` była
taka sama jak między `0` i `1`. W wynikach testowych regresja logistyczna z
one-hot uzyskała macro F1 równe 0.741, wyraźnie więcej niż wariant z kodami
stanów, dla którego macro F1 wyniosło 0.584. Największa różnica dotyczy klasy
podejrzanej: wariant z kodami stanów jej nie rozpoznał, a wariant one-hot
osiągnął recall 0.333.

=== LDA, QDA, kNN i naiwny Bayes

LDA i QDA są klasycznymi modelami dyskryminacyjnymi. Ich założenia są słabo
dopasowane do tego zbioru, ponieważ cechy są dyskretne i mają niewiele poziomów.
LDA zakłada podobną macierz kowariancji w klasach, a QDA osobne macierze
kowariancji. Dla QDA zastosowano regularizację, ponieważ klasa podejrzana jest
mała.

kNN klasyfikuje obserwację na podstawie najbliższych przykładów ze zbioru
treningowego. Dla tego modelu użyto kodowania one-hot, aby nie narzucać
arbitralnej odległości między kodami cech. Liczbę sąsiadów dobrano w walidacji
krzyżowej.

Naiwny klasyfikator Bayesa jest naturalny dla cech dyskretnych, ale zakłada
warunkową niezależność cech przy znanej klasie. EDA pokazała zależności między
częścią cech, więc to założenie jest uproszczone.

Najlepszy wynik w tej grupie uzyskał kNN z kodowaniem one-hot. Na zbiorze
testowym osiągnął dokładność 0.889, balanced accuracy 0.826 i macro F1 0.851.
W walidacji krzyżowej na zbiorze treningowym ten sam model miał średnie macro F1
0.804. Wyniki holdout są więc dobre, ale wymagają potwierdzenia w dalszym
porównaniu z modelami drzewiastymi.

#figure(
  image("../outputs/figures/first_model_comparison.svg", width: 100%),
  caption: [Porównanie pierwszych modeli na zbiorze testowym.],
)

Macierz pomyłek dla najlepszego modelu z tego etapu pokazuje, że kNN dobrze
rozpoznaje klasy phishingowe i legalne. Klasa podejrzana jest trudniejsza, ale
model rozpoznał 14 z 21 przykładów tej klasy. Sześć stron podejrzanych zostało
uznanych za phishingowe.

#figure(
  image("../outputs/figures/first_best_confusion_matrix.svg", width: 70%),
  caption: [Macierz pomyłek modelu kNN z kodowaniem one-hot.],
)

Na tym etapie wniosek jest następujący: sposób reprezentacji cech ma duże
znaczenie. Modele korzystające bezpośrednio z kodów stanów często słabiej radzą
sobie z klasą podejrzaną. Kodowanie one-hot poprawia wyniki regresji
logistycznej i pozwala sensownie zastosować kNN.

== Modele drzewiaste

W kolejnym etapie zastosowano trzy modele drzewiaste: pojedyncze drzewo
decyzyjne z ograniczeniem złożoności, las losowy oraz gradient boosting. Modele
te dobrze pasują do danych dyskretnych, ponieważ nie wymagają normalności,
liniowości ani skalowania cech. Nadal trzeba jednak kontrolować przeuczenie,
zwłaszcza przy małej klasie podejrzanej.

Pojedyncze drzewo ograniczono przez maksymalną głębokość, minimalną liczność
liścia oraz parametr `ccp_alpha`. Taki model jest czytelny, ale jego wynik może
zależeć od pojedynczych podziałów. Las losowy zmniejsza tę niestabilność przez
łączenie wielu drzew. Boosting buduje sekwencję płytkich drzew, które poprawiają
błędy poprzednich etapów.

Najlepszym modelem drzewiastym okazał się las losowy. Na zbiorze testowym
uzyskał accuracy 0.893, balanced accuracy 0.831 i macro F1 0.848. W walidacji
krzyżowej miał średnie macro F1 0.841, czyli wynik spójny z wynikiem holdout.
Pojedyncze drzewo i boosting były słabsze głównie przez gorsze rozpoznawanie
klasy podejrzanej.

#figure(
  image("../outputs/figures/tree_model_comparison.svg", width: 90%),
  caption: [Porównanie modeli drzewiastych na zbiorze testowym.],
)

Macierz pomyłek lasu losowego pokazuje, że model rozpoznał 14 z 21 stron
podejrzanych. Błędy tej klasy rozkładają się między phishing i strony legalne.
Model dobrze rozpoznaje też klasy phishingowe i legalne, odpowiednio 127 z 140
oraz 101 z 110 obserwacji.

#figure(
  image("../outputs/figures/tree_best_confusion_matrix.svg", width: 70%),
  caption: [Macierz pomyłek najlepszego modelu drzewiastego.],
)

== Porównanie modeli

Końcowe porównanie obejmuje wszystkie modele z wcześniejszych etapów. Wybór
modelu nie opiera się tylko na accuracy. Główne kryterium stanowi macro F1,
ponieważ każda klasa ma wtedy podobny wpływ na ocenę. Dodatkowo analizowane są
balanced accuracy i accuracy.

Najlepszy wynik holdout macro F1 uzyskał kNN z kodowaniem one-hot: 0.851. Las
losowy był bardzo blisko: macro F1 0.848. Las losowy miał natomiast wyższą
accuracy (0.893 wobec 0.889) i balanced accuracy (0.831 wobec 0.826), a także
najlepszy średni wynik w walidacji krzyżowej. Różnica między tymi modelami jest
mała, dlatego oba można uznać za dobre rozwiązania dla tego zbioru.

#figure(
  image("../outputs/figures/model_comparison.svg", width: 100%),
  caption: [Porównanie wszystkich modeli na zbiorze testowym.],
)

Jako model końcowy według głównego kryterium holdout macro F1 wybrano kNN
z kodowaniem one-hot. Ten wybór jest uzasadniony tym, że klasa podejrzana jest
mała i nie powinna być pomijana przez miarę oceny. Jednocześnie las losowy jest
najlepszą alternatywą, szczególnie gdy ważniejsza jest stabilność walidacyjna i
interpretowalność przez ważność cech.

#figure(
  image("../outputs/figures/best_model_confusion_matrix.svg", width: 70%),
  caption: [Macierz pomyłek modelu końcowego wybranego po macro F1.],
)

== Interpretowalność

Dla najlepszego modelu drzewiastego obliczono dwa typy ważności cech. Pierwszy
to ważność wbudowana w las losowy, oparta na spadku nieczystości w drzewach.
Drugi to permutation importance, czyli spadek macro F1 po losowym przemieszaniu
wartości danej cechy na zbiorze testowym.

Obie metody wskazują podobny zestaw istotnych predyktorów. Najważniejsze są
`SFH`, `SSLfinal_State`, `URL_of_Anchor`, `Request_URL` i `URL_Length`. Cechy
`having_IP_Address` oraz `age_of_domain` mają mały wpływ w permutation
importance. Dla `age_of_domain` wynik jest lekko ujemny, co oznacza, że po
przemieszaniu tej cechy wynik testowy nie pogorszył się w średniej z powtórzeń.
Nie należy tego interpretować jako rzeczywistego efektu ochronnego, lecz jako
sygnał małej przydatności tej cechy w dopasowanym modelu.

#figure(
  image("../outputs/figures/tree_feature_importance.svg", width: 85%),
  caption: [Ważność cech według lasu losowego.],
)

#figure(
  image("../outputs/figures/tree_permutation_importance.svg", width: 85%),
  caption: [Permutation importance dla lasu losowego, metryka macro F1.],
)

Wykresy partial dependence przygotowano dla trzech najważniejszych cech według
permutation importance i dla klasy phishingowej. Ich rola jest pomocnicza:
pokazują przeciętną zmianę predykcji przy zmianie jednej cechy, ale dla cech
dyskretnych z niewielką liczbą poziomów nie należy ich traktować jak gładkich
zależności funkcyjnych.

#figure(
  image("../outputs/figures/tree_pdp.svg", width: 100%),
  caption: [Partial dependence dla najważniejszych cech i klasy phishingowej.],
)

Nie użyto SHAP w głównej analizie. Dla tego zbioru liczba cech jest mała, a
ważność cech, permutation importance, macierze pomyłek i PDP dają wystarczającą
interpretację bez dokładania kolejnego narzędzia.
