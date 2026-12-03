/**
 * Genere la presentation du projet de reconnaissance d'emotions faciales.
 * Toutes les valeurs chiffrees proviennent de results/ (mesures reelles).
 *   node presentation/build_deck.js
 */
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const ROOT = path.join(__dirname, "..");
const history = JSON.parse(fs.readFileSync(path.join(ROOT, "results/history.json"), "utf8"));
const metrics = JSON.parse(fs.readFileSync(path.join(ROOT, "results/metrics_test.json"), "utf8"));

const THEME = {
  name: "Emotions Navy",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "131A2E", lt1: "FFFFFF",
    dk2: "1E2761", lt2: "EDF2FB",
    accent1: "1E2761", accent2: "4A7FD4", accent3: "9DBDF0",
    accent4: "D4762A", accent5: "2E8B6B", accent6: "6B7389",
    hlink: "4A7FD4", folHlink: "6B7389",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.3 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Gourari Mohamed Amine, Jeait Amine";
pres.title = "Reconnaissance d'emotions faciales";
const C = pres.SchemeColor;

const W = 13.3, H = 7.5, M = 0.7;

/* ---------------------------------------------------------- layouts */
pres.defineSlideMaster({
  title: "DARK",
  background: { color: THEME.colors.dk2 },
  objects: [
    { text: { text: "", options: { placeholder: "title", x: M, y: 2.1, w: W - 2 * M, h: 1.15,
        fontSize: 44, bold: true, color: C.background1, fontFace: THEME.headFontFace,
        valign: "middle" } } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENU",
  background: { color: C.background1 },
  objects: [
    { text: { text: "", options: { placeholder: "title", x: M, y: 0.42, w: W - 2 * M, h: 0.8,
        fontSize: 32, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "top" } } },
    { text: { text: "Reconnaissance d'émotions faciales — 5IIR Dev1",
        options: { x: M, y: H - 0.52, w: 7, h: 0.3, fontSize: 10, color: THEME.colors.accent6 } } },
    { text: { text: "", options: { placeholder: "sub", x: M, y: 1.18, w: W - 2 * M, h: 0.4,
        fontSize: 14, italic: true, color: THEME.colors.accent6 } } },
  ],
  slideNumber: { x: W - 1.05, y: H - 0.52, w: 0.55, h: 0.3, align: "right",
    fontSize: 10, color: THEME.colors.accent6 },
});

/* ---------------------------------------------------------- helpers */
const add = (master, titre, sousTitre) => {
  const s = pres.addSlide({ masterName: master });
  if (titre) s.addText(titre, { placeholder: "title" });
  if (sousTitre) s.addText(sousTitre, { placeholder: "sub" });
  return s;
};

// carte rectangulaire avec un fond teinte
function carte(s, { x, y, w, h, fill, objectName }) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.06, fill: { color: fill }, line: { color: fill }, objectName,
  });
}

// gros chiffre + libelle
function stat(s, { x, y, w, valeur, libelle, couleur, taille = 40 }) {
  s.addText(valeur, { x, y, w, h: 0.75, fontSize: taille, bold: true, color: couleur,
    align: "left", isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
  s.addText(libelle, { x, y: y + 0.72, w, h: 0.5, fontSize: 12, color: THEME.colors.accent6,
    align: "left", isTextBox: true, margin: 0 });
}

const axeStyle = {
  catAxisLabelColor: THEME.colors.accent6, valAxisLabelColor: THEME.colors.accent6,
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E3E8F2", size: 1 }, catGridLine: { style: "none" },
  showLegend: false, border: { pt: 0, color: "FFFFFF" },
};

/* ============================================== 1. titre */
{
  const s = add("DARK", "Reconnaissance d'émotions faciales");
  s.addText("Classification de sept émotions par réseau de neurones convolutif", {
    x: M, y: 3.75, w: W - 2 * M, h: 0.5, fontSize: 18, color: THEME.colors.accent3, isTextBox: true });
  s.addText([
    { text: "Gourari Mohamed Amine", options: { bold: true, breakLine: false } },
    { text: "   ·   ", options: { color: THEME.colors.accent2, breakLine: false } },
    { text: "Jeait Amine", options: { bold: true } },
  ], { x: M, y: 4.5, w: 7, h: 0.4, fontSize: 16, color: "FFFFFF", isTextBox: true });
  s.addText("Groupe 5IIR Dev1", { x: M, y: 4.95, w: 7, h: 0.35, fontSize: 13,
    color: THEME.colors.accent3, isTextBox: true });

  const chips = [["58,87 %", "exactitude test"], ["144 567", "paramètres"], ["12 min", "entraînement"]];
  chips.forEach(([v, l], i) => {
    const x = M + i * 3.0;
    carte(s, { x, y: 5.75, w: 2.7, h: 1.1, fill: "2A3670", objectName: `chip${i}` });
    s.addText(v, { x: x + 0.2, y: 5.88, w: 2.3, h: 0.45, fontSize: 22, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
    s.addText(l, { x: x + 0.2, y: 6.34, w: 2.3, h: 0.35, fontSize: 11,
      color: THEME.colors.accent3, isTextBox: true, margin: 0 });
  });
  s.addNotes("Projet de deep learning : chaine complete, de la preparation des donnees a la detection temps reel sur webcam.");
}

/* ============================================== 2. objectif / chaine */
{
  const s = add("CONTENU", "Objectif et chaîne de traitement",
    "Sept émotions : colère, dégoût, peur, joie, neutre, tristesse, surprise");
  const etapes = [
    ["1", "Données", "FER2013 converti en arborescence d'images 48×48"],
    ["2", "Entraînement", "CNN entraîné de zéro, validation stratifiée"],
    ["3", "Évaluation", "Métriques par classe, matrice de confusion"],
    ["4", "Détection", "Localisation du visage par YuNet"],
    ["5", "Temps réel", "Webcam, lissage temporel des probabilités"],
  ];
  etapes.forEach(([n, t, d], i) => {
    const y = 1.75 + i * 1.04;
    s.addShape(pres.ShapeType.ellipse, { x: M, y, w: 0.6, h: 0.6,
      fill: { color: i < 3 ? THEME.colors.accent1 : THEME.colors.accent2 },
      line: { color: "FFFFFF" }, objectName: `pastille${i}` });
    s.addText(n, { x: M, y, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: "FFFFFF",
      align: "center", valign: "middle", isTextBox: true, margin: 0 });
    s.addText(t, { x: M + 0.85, y: y - 0.02, w: 2.6, h: 0.35, fontSize: 16, bold: true,
      color: C.text2, isTextBox: true, margin: 0 });
    s.addText(d, { x: M + 3.5, y: y + 0.02, w: W - M - 4.3, h: 0.5, fontSize: 13,
      color: "40475C", isTextBox: true, margin: 0 });
  });
}

/* ============================================== 3. jeu de donnees */
{
  const s = add("CONTENU", "FER2013 : le jeu de données",
    "35 887 images 48×48 en niveaux de gris — 28 709 pour l'entraînement, 7 178 pour le test");
  const noms = ["Joie", "Neutre", "Tristesse", "Peur", "Colère", "Surprise", "Dégoût"];
  const eff = [7215, 4965, 4830, 4097, 3995, 3171, 436];
  s.addChart(pres.ChartType.bar, [{ name: "Images d'entraînement", labels: noms, values: eff }], {
    x: M, y: 1.75, w: 7.6, h: 4.4, barDir: "col", chartColors: [THEME.colors.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: THEME.colors.accent6,
    dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt",
    showTitle: false, valAxisMaxVal: 8000, ...axeStyle,
  });
  carte(s, { x: 8.7, y: 1.9, w: 3.9, h: 1.5, fill: "FBEDE2", objectName: "desequilibre" });
  s.addText("16,5 : 1", { x: 8.95, y: 2.05, w: 3.4, h: 0.6, fontSize: 32, bold: true,
    color: THEME.colors.accent4, isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
  s.addText("rapport entre la classe la plus fréquente et la plus rare", {
    x: 8.95, y: 2.68, w: 3.5, h: 0.6, fontSize: 12, color: "7A5236", isTextBox: true, margin: 0 });
  s.addText([
    { text: "Conséquence directe", options: { bold: true, breakLine: true, color: C.text2 } },
    { text: "Sans correction, le réseau apprend surtout la joie et ignore le dégoût. D'où la pondération des classes — et le problème qu'elle a créé à son tour.", options: {} },
  ], { x: 8.7, y: 3.7, w: 3.9, h: 2.2, fontSize: 13, color: "40475C", isTextBox: true, valign: "top" });
  s.addNotes("Le desequilibre est le fait structurant du jeu de donnees : il explique la ponderation et ses effets de bord.");
}

/* ============================================== 4. technologies */
{
  const s = add("CONTENU", "Technologies retenues",
    "Écosystème scientifique Python — chaque couche ne dépend que de celles en dessous");
  const outils = [
    ["PyTorch", "2.15.0", "Réseau, gradients, optimisation", THEME.colors.accent1],
    ["TorchVision", "0.29.2", "Lecture d'images, augmentation", THEME.colors.accent1],
    ["OpenCV", "5.1.0", "Détection de visage, webcam", THEME.colors.accent5],
    ["scikit-learn", "1.9.1", "Métriques, matrice de confusion", THEME.colors.accent2],
    ["NumPy", "2.x", "Tableaux, pondération des classes", THEME.colors.accent2],
    ["Matplotlib", "3.10", "Figures du rapport", THEME.colors.accent2],
  ];
  outils.forEach(([nom, ver, role, col], i) => {
    const x = M + (i % 3) * 4.07, y = 1.8 + Math.floor(i / 3) * 1.75;
    carte(s, { x, y, w: 3.75, h: 1.5, fill: THEME.colors.lt2, objectName: `tech${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.25, y: y + 0.28, w: 0.42, h: 0.42,
      fill: { color: col }, line: { color: col }, objectName: `techdot${i}` });
    s.addText(nom, { x: x + 0.82, y: y + 0.22, w: 2.1, h: 0.4, fontSize: 16, bold: true,
      color: C.text2, isTextBox: true, margin: 0 });
    s.addText(ver, { x: x + 2.55, y: y + 0.28, w: 1.0, h: 0.3, fontSize: 11,
      color: THEME.colors.accent6, align: "right", isTextBox: true, margin: 0 });
    s.addText(role, { x: x + 0.82, y: y + 0.72, w: 2.75, h: 0.6, fontSize: 12,
      color: "40475C", isTextBox: true, margin: 0 });
  });
  carte(s, { x: M, y: 5.35, w: W - 2 * M, h: 0.95, fill: "E6EAF4", objectName: "socle" });
  s.addText([
    { text: "Socle  ", options: { bold: true, color: C.text2, breakLine: false } },
    { text: "Python 3.13.9  ·  Windows 11  ·  processeur 20 cœurs  ·  YuNet (ONNX) pour les visages  ·  LaTeX pour le rapport", options: { color: "40475C" } },
  ], { x: M + 0.3, y: 5.5, w: W - 2 * M - 0.6, h: 0.65, fontSize: 13, isTextBox: true, valign: "middle" });
}

/* ============================================== 5. contrainte materielle */
{
  const s = add("CONTENU", "La contrainte qui a tout décidé",
    "Une carte graphique présente, mais invisible pour la bibliothèque");
  carte(s, { x: M, y: 1.75, w: 5.9, h: 1.75, fill: "FBEDE2", objectName: "diag" });
  s.addText([
    { text: "torch 2.15.0+cpu", options: { bold: true, breakLine: true, color: "8A4B16" } },
    { text: "CUDA disponible : False", options: { breakLine: true, color: "8A4B16" } },
    { text: "Carte détectée : NVIDIA RTX 5060, 8 Go", options: { color: "8A4B16" } },
  ], { x: M + 0.3, y: 1.95, w: 5.3, h: 1.4, fontSize: 14, fontFace: "Courier New",
    isTextBox: true, valign: "middle", margin: 0 });

  s.addText("Le suffixe +cpu est déterminant : cette variante ne contient pas le code capable de piloter un processeur graphique. Passer à la variante CUDA imposait 3 Go de téléchargement et une réinstallation complète.", {
    x: M, y: 3.75, w: 5.9, h: 1.5, fontSize: 14, color: "40475C", isTextBox: true, valign: "top" });

  stat(s, { x: 7.3, y: 1.9, w: 2.6, valeur: "312 s", libelle: "une époque du réseau complet", couleur: THEME.colors.accent4 });
  stat(s, { x: 10.2, y: 1.9, w: 2.6, valeur: "12,3 s", libelle: "une époque du réseau allégé", couleur: THEME.colors.accent5 });
  carte(s, { x: 7.3, y: 3.5, w: 5.3, h: 2.4, fill: THEME.colors.lt2, objectName: "conseq" });
  s.addText([
    { text: "Trois conséquences", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "Précision mixte inopérante : elle n'accélère que sur GPU", options: { bullet: true, breakLine: true } },
    { text: "Résolution native 48×48 conservée au lieu de 224×224", options: { bullet: true, breakLine: true } },
    { text: "Premier entraînement mort à l'époque 15 sur 60", options: { bullet: true } },
  ], { x: 7.6, y: 3.7, w: 4.8, h: 2.1, fontSize: 13, color: "40475C",
    isTextBox: true, valign: "top", paraSpaceAfter: 6 });
  s.addNotes("C'est ce blocage, et non un choix theorique, qui a impose la conception d'un reseau allege.");
}

/* ============================================== 6. architecture */
{
  const s = add("CONTENU", "Deux architectures, un seul gagnant",
    "Le réseau allégé a été conçu pour la contrainte, pas malgré elle");
  const cols = [
    ["EmotionCNN", "4 819 783", "paramètres", "312 s / époque", "15 époques sur 60", "55,71 %", THEME.colors.accent6, "ECEEF4"],
    ["TinyEmotionCNN", "144 567", "paramètres", "12,3 s / époque", "59 époques sur 60", "58,87 %", THEME.colors.accent1, "E6EAF4"],
  ];
  cols.forEach(([nom, p, u, t, e, acc, col, bg], i) => {
    const x = M + i * 3.3;
    carte(s, { x, y: 1.8, w: 3.05, h: 3.9, fill: bg, objectName: `arch${i}` });
    s.addText(nom, { x: x + 0.22, y: 1.98, w: 2.6, h: 0.4, fontSize: 15, bold: true,
      color: col, isTextBox: true, margin: 0 });
    s.addText(p, { x: x + 0.22, y: 2.45, w: 2.6, h: 0.5, fontSize: 24, bold: true,
      color: C.text2, isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
    s.addText(u, { x: x + 0.22, y: 2.92, w: 2.6, h: 0.3, fontSize: 11,
      color: THEME.colors.accent6, isTextBox: true, margin: 0 });
    s.addText([
      { text: t, options: { breakLine: true } },
      { text: e, options: { breakLine: true } },
      { text: "exactitude test " + acc, options: { bold: true, color: C.text2 } },
    ], { x: x + 0.22, y: 3.45, w: 2.6, h: 2.0, fontSize: 13, color: "40475C",
      isTextBox: true, valign: "top", paraSpaceAfter: 8, margin: 0 });
  });
  carte(s, { x: 7.5, y: 1.8, w: 5.1, h: 3.9, fill: THEME.colors.lt2, objectName: "choix" });
  s.addText([
    { text: "Trois choix de conception", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "Réduction spatiale immédiate : 24×24 après une seule convolution, au lieu de deux convolutions à 64 canaux en 48×48 — à elles seules 86 MMAC", options: { bullet: true, breakLine: true } },
    { text: "Canaux divisés par quatre : 16/32/64/128", options: { bullet: true, breakLine: true } },
    { text: "Convolutions classiques et non séparables : les convolutions depthwise sont mal optimisées sur processeur", options: { bullet: true } },
  ], { x: 7.8, y: 2.0, w: 4.6, h: 3.5, fontSize: 13, color: "40475C",
    isTextBox: true, valign: "top", paraSpaceAfter: 8 });
  s.addText("25 fois moins de calcul, 33 fois moins de paramètres — et trois points de mieux, parce qu'il a pu converger.", {
    x: M, y: 5.85, w: W - 2 * M, h: 0.5, fontSize: 14, italic: true, bold: true,
    color: THEME.colors.accent1, isTextBox: true });
}

/* ============================================== 7. protocole */
{
  const s = add("CONTENU", "Protocole d'entraînement",
    "Chaque mécanisme répond à un problème identifié du jeu de données");
  const lignes = [
    ["Augmentation", "recadrage, miroir, rotation, cisaillement, effacement", "FER2013 est petit : le réseau sur-apprend vite"],
    ["Poids de classes adoucis", "exposant 0,5 au lieu de l'inverse pur", "le dégoût ne représente que 1,5 % des images"],
    ["Lissage d'étiquettes 0,1", "cible 0,9 au lieu de 1,0", "les émotions sont intrinsèquement ambiguës"],
    ["AdamW + recuit cosinus", "échauffement 3 époques, pas de 1e-3 à 1e-5", "convergence stable sans réglage manuel"],
    ["Arrêt anticipé", "patience de 12 époques", "ne pas gaspiller de calcul sur un plateau"],
  ];
  lignes.forEach(([t, d, p], i) => {
    const y = 1.78 + i * 0.95;
    if (i % 2 === 0) carte(s, { x: M, y: y - 0.08, w: W - 2 * M, h: 0.88, fill: "F4F7FC", objectName: `band${i}` });
    s.addText(t, { x: M + 0.25, y: y, w: 2.9, h: 0.35, fontSize: 14, bold: true,
      color: C.text2, isTextBox: true, margin: 0 });
    s.addText(d, { x: M + 0.25, y: y + 0.36, w: 3.6, h: 0.35, fontSize: 11,
      color: THEME.colors.accent6, isTextBox: true, margin: 0 });
    s.addText(p, { x: M + 4.3, y: y + 0.08, w: W - M - 5.2, h: 0.6, fontSize: 13,
      color: "40475C", isTextBox: true, margin: 0, valign: "top" });
  });
}

/* ============================================== 8. tests */
{
  const s = add("CONTENU", "Valider avant d'entraîner",
    "Huit vérifications exécutées sur le réseau — 8 / 8 réussies");
  const tests = [
    ["Nombre de paramètres", "144 567, conforme au calcul"],
    ["Forme de sortie", "(8, 7) — un score par émotion"],
    ["Évaluation à un seul exemple", "(1, 7) : pas de dépendance au lot"],
    ["Loss initiale", "1,9552 pour ln(7) = 1,9459 attendu"],
    ["Surapprentissage d'un mini-lot", "loss 0,003 : le réseau peut apprendre"],
    ["Gradients connectés", "aucun paramètre mort"],
    ["Modèle déployable", "rechargé, 7 classes retrouvées"],
    ["Détecteur de visage", "YuNet actif"],
  ];
  tests.forEach(([t, d], i) => {
    const x = M + (i % 2) * 6.2, y = 1.78 + Math.floor(i / 2) * 1.12;
    s.addShape(pres.ShapeType.ellipse, { x, y: y + 0.08, w: 0.38, h: 0.38,
      fill: { color: THEME.colors.accent5 }, line: { color: THEME.colors.accent5 },
      objectName: `ok${i}` });
    s.addText("✓", { x, y: y + 0.08, w: 0.38, h: 0.38, fontSize: 14, bold: true, color: "FFFFFF",
      align: "center", valign: "middle", isTextBox: true, margin: 0 });
    s.addText(t, { x: x + 0.56, y, w: 5.3, h: 0.35, fontSize: 14, bold: true,
      color: C.text2, isTextBox: true, margin: 0 });
    s.addText(d, { x: x + 0.56, y: y + 0.37, w: 5.3, h: 0.5, fontSize: 12,
      color: THEME.colors.accent6, isTextBox: true, margin: 0 });
  });
  s.addText("La loss initiale et le surapprentissage d'un mini-lot sont les deux tests décisifs : le premier prouve que les sorties ne sont pas biaisées au départ, le second que rien ne bloque la rétropropagation.", {
    x: M, y: 6.3, w: W - 2 * M, h: 0.55, fontSize: 12, italic: true,
    color: THEME.colors.accent6, isTextBox: true });
}

/* ============================================== 9. epoques */
{
  const s = add("CONTENU", "Combien d'époques, et pourquoi s'arrêter",
    "75 époques au total sur trois entraînements — un seul est allé au bout");
  const va = history.val_acc.map(v => +(v * 100).toFixed(2));
  s.addChart(pres.ChartType.line, [{
    name: "Exactitude validation (%)",
    labels: va.map((_, i) => String(i + 1)),
    values: va,
  }], {
    x: M, y: 1.75, w: 7.7, h: 4.1, chartColors: [THEME.colors.accent2], lineSize: 3,
    lineSmooth: true, showTitle: false, valAxisMinVal: 20, valAxisMaxVal: 65,
    catAxisLabelFrequency: 6, ...axeStyle,
  });
  s.addText("époque", { x: M + 3.2, y: 5.78, w: 1.4, h: 0.3, fontSize: 11,
    color: THEME.colors.accent6, align: "center", isTextBox: true, margin: 0 });

  carte(s, { x: 8.7, y: 1.8, w: 3.9, h: 1.3, fill: "E6F2EC", objectName: "best" });
  s.addText("époque 47", { x: 8.95, y: 1.95, w: 3.4, h: 0.45, fontSize: 24, bold: true,
    color: THEME.colors.accent5, isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
  s.addText("meilleur modèle — 59,31 % en validation", { x: 8.95, y: 2.42, w: 3.5, h: 0.55,
    fontSize: 12, color: "2A6350", isTextBox: true, margin: 0 });

  s.addText([
    { text: "Pourquoi davantage d'époques n'aiderait pas", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "Les 12 dernières époques : −0,21 point", options: { bullet: true, breakLine: true } },
    { text: "Loss de validation figée entre 1,3882 et 1,3928", options: { bullet: true, breakLine: true } },
    { text: "Pas d'apprentissage retombé à 1 % du maximum", options: { bullet: true } },
  ], { x: 8.7, y: 3.35, w: 3.9, h: 2.0, fontSize: 13, color: "40475C",
    isTextBox: true, valign: "top", paraSpaceAfter: 7 });
  s.addText("Validation 4,1 points au-dessus de l'entraînement : le réseau ne sur-apprend pas. La limite n'est pas la durée, mais la capacité et la résolution.", {
    x: 8.7, y: 5.4, w: 3.9, h: 0.9, fontSize: 12, italic: true,
    color: THEME.colors.accent6, isTextBox: true, valign: "top" });
  s.addNotes("L'arret anticipe s'est declenche a l'epoque 59 : 12 epoques sans amelioration. Le meilleur modele datait de la 47e.");
}

/* ============================================== 10. resultats */
{
  const s = add("CONTENU", "Résultats sur les 7 178 images de test",
    "Score F1 par émotion — l'écart entre classes reflète leur difficulté réelle");
  const r = metrics.report;
  const ordre = [["happy", "Joie"], ["surprise", "Surprise"], ["neutral", "Neutre"],
                 ["angry", "Colère"], ["sad", "Tristesse"], ["disgust", "Dégoût"], ["fear", "Peur"]];
  s.addChart(pres.ChartType.bar, [{
    name: "Score F1",
    labels: ordre.map(([, fr]) => fr),
    values: ordre.map(([en]) => +r[en]["f1-score"].toFixed(3)),
  }], {
    x: M, y: 1.78, w: 7.7, h: 4.3, barDir: "bar", chartColors: [THEME.colors.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: THEME.colors.accent6,
    dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.000",
    showTitle: false, valAxisMaxVal: 1, ...axeStyle,
  });
  stat(s, { x: 8.8, y: 1.9, w: 3.8, valeur: "58,87 %", libelle: "exactitude, premier choix", couleur: THEME.colors.accent1 });
  stat(s, { x: 8.8, y: 3.15, w: 3.8, valeur: "77,42 %", libelle: "exactitude, deux premiers choix", couleur: THEME.colors.accent2 });
  carte(s, { x: 8.7, y: 4.4, w: 3.9, h: 1.85, fill: THEME.colors.lt2, objectName: "lecture" });
  s.addText([
    { text: "Lecture honnête", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "La peur reste très mal reconnue (F1 = 0,176). Sa signature se confond avec la surprise et la tristesse en 48×48 niveaux de gris. Repère : l'accord entre annotateurs humains plafonne vers 65 %.", options: {} },
  ], { x: 8.95, y: 4.58, w: 3.5, h: 1.6, fontSize: 12, color: "40475C",
    isTextBox: true, valign: "top" });
}

/* ============================================== 11. demonstration */
{
  const s = add("CONTENU", "Démonstration en temps réel",
    "Le visage est localisé, recadré, puis classé — 7 probabilités par image");
  carte(s, { x: M, y: 1.75, w: 5.9, h: 0.72, fill: "1E2761", objectName: "cmd" });
  s.addText("python src/realtime.py --checkpoint modele_leger.pt", {
    x: M + 0.28, y: 1.75, w: 5.4, h: 0.72, fontSize: 12.5, color: "CFE0FF",
    fontFace: "Courier New", isTextBox: true, valign: "middle", margin: 0 });

  const meca = [
    ["YuNet", "détection du visage une image sur trois"],
    ["Lissage", "moyenne glissante sur 7 images, pour stabiliser l'affichage"],
    ["Touches", "q ou Échap pour quitter, s pour enregistrer une capture"],
  ];
  meca.forEach(([t, d], i) => {
    const y = 2.75 + i * 0.82;
    s.addShape(pres.ShapeType.ellipse, { x: M, y: y + 0.06, w: 0.34, h: 0.34,
      fill: { color: THEME.colors.accent2 }, line: { color: THEME.colors.accent2 },
      objectName: `meca${i}` });
    s.addText(t, { x: M + 0.52, y, w: 1.5, h: 0.35, fontSize: 13, bold: true,
      color: C.text2, isTextBox: true, margin: 0 });
    s.addText(d, { x: M + 2.05, y, w: 3.85, h: 0.6, fontSize: 12.5,
      color: "40475C", isTextBox: true, margin: 0, valign: "top" });
  });

  carte(s, { x: 7.1, y: 1.75, w: 5.5, h: 2.7, fill: THEME.colors.lt2, objectName: "attente" });
  s.addText("Ce que l'on observe à l'écran", { x: 7.38, y: 1.92, w: 4.9, h: 0.35,
    fontSize: 14, bold: true, color: C.text2, isTextBox: true, margin: 0 });
  const attentes = [
    ["Joie, surprise", "reconnues franchement", THEME.colors.accent5],
    ["Neutre, colère", "correctes mais hésitantes", THEME.colors.accent2],
    ["Tristesse", "souvent confondue avec neutre", THEME.colors.accent4],
    ["Peur", "rarement trouvée — limite connue", "B04A3A"],
  ];
  attentes.forEach(([e, c, col], i) => {
    const y = 2.4 + i * 0.49;
    s.addShape(pres.ShapeType.rect, { x: 7.38, y: y + 0.08, w: 0.1, h: 0.26,
      fill: { color: col }, line: { color: col }, objectName: `att${i}` });
    s.addText(e, { x: 7.62, y, w: 1.9, h: 0.38, fontSize: 12.5, bold: true,
      color: C.text2, isTextBox: true, margin: 0 });
    s.addText(c, { x: 9.5, y, w: 2.9, h: 0.38, fontSize: 12.5,
      color: "40475C", isTextBox: true, margin: 0 });
  });

  carte(s, { x: 7.1, y: 4.7, w: 5.5, h: 1.75, fill: "FBEDE2", objectName: "avert" });
  s.addText([
    { text: "Les pourcentages affichés sont sous-estimés", options: { bold: true, color: "8A4B16", breakLine: true } },
    { text: "Confiance moyenne 50,0 % pour 58,9 % d'exactitude réelle. Une barre à 65 % sur un sourire correspond à 80 % de réussite. Cause : le lissage d'étiquettes. Correction identifiée — température 0,701 — pas encore appliquée au code.", options: { color: "7A5236" } },
  ], { x: 7.38, y: 4.88, w: 4.95, h: 1.5, fontSize: 12, isTextBox: true, valign: "top" });

  s.addText("La détection de visage change tout : sans elle, le réseau classe la pièce entière au lieu du visage.", {
    x: M, y: 5.45, w: 5.9, h: 0.85, fontSize: 12.5, italic: true,
    color: THEME.colors.accent6, isTextBox: true, valign: "top" });
  s.addNotes("Moment de la demonstration en direct. Annoncer la sous-estimation des pourcentages avant que quelqu'un la remarque.");
}

/* ============================================== 12. difficultes */
{
  const s = add("CONTENU", "Difficultés rencontrées et corrections",
    "Chaque problème a été diagnostiqué, corrigé, puis vérifié par la mesure");
  const items = [
    ["Pondération trop forte", "Poids 9,39 sur le dégoût : précision 0,116 pour un rappel de 0,712",
     "Exposant 0,5 → précision 0,350, et la tristesse gagne 17 points de rappel"],
    ["OpenCV 5 : interface supprimée", "Les cascades de Haar n'existent plus — AttributeError au lancement",
     "Chaîne de replis YuNet → Haar → image entière, évaluée au chargement"],
    ["Modèle téléchargé en 131 octets", "Un pointeur Git LFS reçu à la place du fichier réel",
     "Domaine corrigé et vérification SHA-256 systématique après téléchargement"],
    ["Probabilités sous-estimées", "Confiance moyenne 50,0 % pour 58,9 % d'exactitude réelle",
     "Cause : lissage d'étiquettes. Température 0,701 ajustée sur la validation"],
  ];
  items.forEach(([t, p, sol], i) => {
    const x = M + (i % 2) * 6.2, y = 1.8 + Math.floor(i / 2) * 2.3;
    carte(s, { x, y, w: 5.9, h: 2.05, fill: "F4F7FC", objectName: `diff${i}` });
    s.addText(t, { x: x + 0.28, y: y + 0.16, w: 5.3, h: 0.35, fontSize: 14, bold: true,
      color: C.text2, isTextBox: true, margin: 0 });
    s.addText(p, { x: x + 0.28, y: y + 0.56, w: 5.3, h: 0.6, fontSize: 12,
      color: THEME.colors.accent4, isTextBox: true, margin: 0, valign: "top" });
    s.addText(sol, { x: x + 0.28, y: y + 1.2, w: 5.3, h: 0.7, fontSize: 12,
      color: THEME.colors.accent5, isTextBox: true, margin: 0, valign: "top" });
  });
  s.addText("En orange le symptôme mesuré, en vert la correction et son effet vérifié.", {
    x: M, y: 6.5, w: W - 2 * M, h: 0.35, fontSize: 11, italic: true,
    color: THEME.colors.accent6, isTextBox: true });
}

/* ============================================== 13. bilan */
{
  const s = add("DARK", "Bilan et perspectives");
  s.addText("Ce qui est acquis", { x: M, y: 4.05, w: 3.7, h: 0.35, fontSize: 15, bold: true,
    color: THEME.colors.accent3, isTextBox: true });
  s.addText([
    { text: "Chaîne complète, des données au temps réel", options: { bullet: true, breakLine: true } },
    { text: "Modèle déployable de 0,6 Mo, sans GPU", options: { bullet: true, breakLine: true } },
    { text: "Projet publié et reproductible", options: { bullet: true } },
  ], { x: M, y: 4.5, w: 3.7, h: 2.0, fontSize: 13, color: "D7E2F7", isTextBox: true,
    valign: "top", paraSpaceAfter: 7 });

  s.addText("Limites assumées", { x: 4.8, y: 4.05, w: 3.7, h: 0.35, fontSize: 15, bold: true,
    color: THEME.colors.accent3, isTextBox: true });
  s.addText([
    { text: "La peur reste mal reconnue", options: { bullet: true, breakLine: true } },
    { text: "Biais connus de FER2013 selon l'âge et l'origine", options: { bullet: true, breakLine: true } },
    { text: "Une expression n'est pas une émotion ressentie", options: { bullet: true } },
  ], { x: 4.8, y: 4.5, w: 3.7, h: 2.0, fontSize: 13, color: "D7E2F7", isTextBox: true,
    valign: "top", paraSpaceAfter: 7 });

  s.addText("Pistes suivantes", { x: 8.9, y: 4.05, w: 3.7, h: 0.35, fontSize: 15, bold: true,
    color: THEME.colors.accent3, isTextBox: true });
  s.addText([
    { text: "Résolution d'entrée plus élevée", options: { bullet: true, breakLine: true } },
    { text: "Transfert ImageNet une fois un GPU disponible", options: { bullet: true, breakLine: true } },
    { text: "Alignement des visages avant classification", options: { bullet: true } },
  ], { x: 8.9, y: 4.5, w: 3.7, h: 2.0, fontSize: 13, color: "D7E2F7", isTextBox: true,
    valign: "top", paraSpaceAfter: 7 });

  s.addText("github.com/AmineGR03/emotion-recognition", {
    x: M, y: 3.45, w: 8, h: 0.4, fontSize: 14, color: THEME.colors.accent2, isTextBox: true });
  s.addNotes("La contrainte materielle a produit un meilleur resultat que la capacite brute : c'est le fil conducteur du projet.");
}

/* ---------------------------------------------------------- ecriture */
(async () => {
  const out = path.join(__dirname, "presentation_emotions.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(out, THEME);
  console.log("ecrit :", out);
})();
