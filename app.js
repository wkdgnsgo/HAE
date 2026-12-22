const $=s=>document.querySelector(s)
const names=['Golden retriever','Monarch butterfly','Macaw','Lighthouse','Jellyfish','Daisy','Polar bear','Balloon','Goldfinch','Volcano','Hamburger','Macaw','Cliff','Ice cream','Monarch butterfly']
function pager(el,n,draw,noun) {
  let i=0
  el.innerHTML='<span aria-live="polite"></span>'+['Previous','Next'].map((a,j)=>'<button aria-label="'+a+' '+noun+'" class="circle"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8"><path d="'+(j?'M7 4l6 6-6 6':'M13 4l-6 6 6 6')+'"/></svg></button>').join('')
  function update(){el.firstChild.textContent=(i+1)+' / '+n;draw(i)}
  el.querySelectorAll('button').forEach((b,j)=>b.onclick=()=>{i=(i+n+(j?1:-1))%n;update()})
  update()
}
pager($('#pages'),3,i=>$('#samples').innerHTML=names.slice(i*5,i*5+5).map((s,j)=>'<button><img src="s'+(5*i+j)+'.webp" alt="'+s+'"></button>').join(''),'gallery')
pager($('#examples'),10,i=>$('#comparison').innerHTML=['Original','RAE','HAE-G'].map((s,j)=>'<figure><button class="zoom"><img loading="lazy" src="r'+i+'-'+j+'.webp" alt="'+s+' sample '+(i+1)+'"></button><figcaption>'+s+'</figcaption></figure>').join(''),'reconstruction')
const modal=$('dialog')
document.addEventListener('click',e=>{
  const target=e.target.closest('.zoom, #samples button')
  if(!target)return
  const img=target.querySelector('img')
  if(!img || !img.complete || !img.naturalWidth)return
  pauseAll()
  $('dialog img').src=img.src
  $('dialog span').textContent=$('dialog img').alt=img.alt
  modal.showModal()
})
modal.onclick=e=>{if(e.target===modal||e.target.closest('button'))modal.close()}
$('.copy').onclick=async function(){
  try{await navigator.clipboard.writeText($('#bib').textContent);this.textContent='Copied'}
  catch{window.getSelection().selectAllChildren($('#bib'));this.textContent='Text selected'}
  setTimeout(()=>this.textContent='Copy BibTeX',2000)
}
const targets = [[207,'Golden retriever'],[985,'Daisy'],[11,'Goldfinch'],[292,'Tiger'],[404,'Airliner'],[933,'Cheeseburger']]
const frames = [
  [15,19000,'step19k'],
  [28,35000,'step35k'],
  [80,100000,'step100k'],
  [264,330000,'step330k'],
  [516,645000,'step645k'],
  [1000,1251000,'epoch1000']
]
const stages = [
  ['shared','5–6k',[5,6,6,6,6,6],'A common pattern',
   'Across the six labels, the samples share rounded shapes and layers of cream, fruit or chocolate. The resemblance is especially clear in the first row.',
   ['A pale dessert with dark topping','A glass of cream and fruit','A small chocolate-topped dessert','A round dessert with pale pink topping','A slice of cake with dark icing','A red dessert topped with cream']],
  ['misses','8–12k',[8,12,11,9,9,8],'A chick for “goldfinch”',
   'The chick under “goldfinch” is a bird, and the strawberry under “cheeseburger” is food. The watch under “airliner” falls outside the requested category.',
   ['An iguana','A lemon','A yellow chick','A grasshopper','A watch face','A strawberry']],
  ['matches','15–22k',[22,15,19,22,15,17],'Recognizable subjects',
   'For “cheeseburger,” compare the strawberry at 8,000 steps with the bun, cheese and patty visible at 17,000 steps.',
   ['A dog resting on a blue blanket','A white daisy with a yellow center','A yellow bird with black wings','A tiger facing the camera','An airliner on the tarmac','A cheeseburger on a blue plate']]
]
const fmt = n=>n.toLocaleString('en-US')
const previous = $('.back'), next = $('.forward'), play = $('.play')
let current=frames.length-1, timer=0
function pauseAll(){
  clearTimeout(timer)
  timer=0
  play.textContent='Play'
  play.setAttribute('aria-pressed','false')
}
function grid(root,tag,describe,steps){
  const images=targets.map(([id,label],j)=>{
    const figure=document.createElement('figure')
    const button=document.createElement('button')
    button.className='zoom'
    const img=new Image(256,256)
    img.src='training/'+tag+'-'+id+'.png'
    img.alt=describe(label,j)
    button.append(img)
    const caption=document.createElement('figcaption')
    caption.textContent=label
    if(steps){
      const step=document.createElement('span')
      step.textContent=steps[j]+'k'
      caption.append(step)
    }
    figure.append(button,caption)
    return figure
  })
  root.replaceChildren(...images)
}
function controls(root,items,select){
  items.forEach(([title,label],i)=>{
    const b=document.createElement('button')
    b.textContent=title
    b.setAttribute('aria-label',label)
    b.onclick=()=>{pauseAll();select(i)}
    root.append(b)
  })
  root.onkeydown=e=>{
    const i=Array.from(root.children).indexOf(e.target)
    if(i<0)return
    const last=items.length-1
    const dest={ArrowLeft:Math.max(i-1,0),ArrowRight:Math.min(i+1,last),Home:0,End:last}[e.key]
    if(dest===undefined)return
    e.preventDefault()
    const b=root.children[dest]
    b.focus({preventScroll:true})
    b.click()
  }
  return i=>Array.from(root.children).forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
}
const markEpoch=controls($('#epochs'),frames.map(([e,steps])=>[fmt(e),'Epoch '+fmt(e)+', '+fmt(steps)+' steps']),showFrame)
const markStage=controls($('#stages'),stages.map(([,range,,title])=>[range+' steps',range+' steps, '+title]),showStage)
function showFrame(i){
  current=i
  const [e,n,tag]=frames[i]
  const estimated=tag!=='epoch1000'
  const title=estimated?'≈ '+fmt(e)+' epochs':'Epoch '+fmt(e)
  $('#budget').textContent=title
  $('#source').innerHTML=fmt(n)+' training steps<br>'+(estimated?'W&amp;B validation samples':'EMA weights · HAE-G · 50 unguided steps')
  previous.disabled=i===0
  next.disabled=i===frames.length-1
  markEpoch(i)
  grid($('#progress-grid'),tag,label=>label+' · '+title+' · '+fmt(n)+' training steps')
}
function showStage(i){
  const [tag,range,steps,title,copy,descriptions]=stages[i]
  markStage(i)
  $('#observation').innerHTML='<h3>'+title+'</h3><p>'+copy+'</p>'
  grid($('#early-grid'),tag,(label,j)=>descriptions[j]+' · Target “'+label+'” · '+fmt(steps[j]*1000)+' steps',steps)
}
previous.onclick=()=>{pauseAll();showFrame(Math.max(0,current-1))}
next.onclick=()=>{pauseAll();showFrame(Math.min(frames.length-1,current+1))}
play.onclick=()=>{
  if(timer)return pauseAll()
  if(current===frames.length-1)showFrame(0)
  play.textContent='Pause'
  play.setAttribute('aria-pressed','true')
  function advance(){
    if(Array.from(document.querySelectorAll('#progress-grid img')).some(img=>!img.complete)){
      timer=setTimeout(advance,200)
      return
    }
    showFrame(current+1)
    if(current===frames.length-1)pauseAll()
    else timer=setTimeout(advance,2100)
  }
  timer=setTimeout(advance,2100)
}
showFrame(current)
showStage(0)
document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseAll()})
$('.cross').onclick=pauseAll
