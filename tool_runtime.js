/* Safe, allow-listed tool calling for the experimental Danya GPT model. */
(function(root){
"use strict";
function calculate(expression){
 const source=String(expression||"").trim();
 if(!source||source.length>200)throw new Error("Выражение пустое или слишком длинное");
 const tokens=source.match(/(?:\\d+(?:\\.\\d*)?|\\.\\d+|[()+\\-*/])/g)||[];
 if(tokens.join("")!==source.replace(/\\s+/g,""))throw new Error("Разрешены только числа, скобки и операции + - * /");
 let index=0;
 function primary(){
  let sign=1;
  if(tokens[index]==="+"||tokens[index]==="-"){if(tokens[index]==="-")sign=-1;index++}
  const token=tokens[index++];
  if(token==="("){const value=expression();if(tokens[index]!==")")throw new Error("Не закрыта скобка");index++;return sign*value}
  if(token===undefined||!/^\\d+(?:\\.\\d*)?$|^\\.\\d+$/.test(token))throw new Error("Ожидалось число");
  return sign*Number(token);
 }
 function term(){
  let value=primary();
  while(tokens[index]==="*"||tokens[index]==="/"){
   const op=tokens[index++],right=primary();
   if(op==="/"&&right===0)throw new Error("Деление на ноль");
   value=op==="*"?value*right:value/right;
  }
  return value;
 }
 function expression(){
  let value=term();
  while(tokens[index]==="+"||tokens[index]==="-"){
   const op=tokens[index++],right=term();value=op==="+"?value+right:value-right;
  }
  return value;
 }
 const result=expression();
 if(index!==tokens.length||!Number.isFinite(result))throw new Error("Некорректное или слишком большое выражение");
 return Number(result.toPrecision(12));
}
function parseToolCall(output){
 const text=String(output||"").trim();
 const match=text.match(/<tool_call>\\s*([\\s\\S]*?)\\s*<\\/tool_call>/i);
 if(!match)return null;
 let value;
 try{value=JSON.parse(match[1])}catch(_){return null}
 if(!value||typeof value!=="object"||Array.isArray(value)||!["web_search","calculator"].includes(value.name))return null;
 const args=value.arguments;
 if(!args||typeof args!=="object"||Array.isArray(args))return null;
 const key=value.name==="web_search"?"query":"expression";
 if(typeof args[key]!=="string"||!args[key].trim()||args[key].length>500)return null;
 if(Object.keys(args).some(k=>k!==key))return null;
 return {name:value.name,arguments:{[key]:args[key].trim()}};
}
async function execute(call,handlers){
 if(!call||!["web_search","calculator"].includes(call.name))throw new Error("Инструмент не разрешён");
 const key=call.name;
 if(!handlers||typeof handlers[key]!=="function")throw new Error("Инструмент не подключён: "+key);
 return await handlers[key](call.arguments);
}
function buildPrompt(question){
 return [
  "Ты — экспериментальная модель Danya GPT. Выбирай инструмент только если он действительно нужен.",
  "Доступные инструменты:",
  'web_search(query: string) — поиск актуальной информации в интернете.',
  'calculator(expression: string) — безопасный арифметический расчёт.',
  'Если нужен инструмент, верни только один вызов в точном формате: <tool_call>{"name":"calculator","arguments":{"expression":"12 * 13"}}</tool_call>.',
  'Для поиска используй: <tool_call>{"name":"web_search","arguments":{"query":"тема поиска"}}</tool_call>.',
  "Не добавляй Markdown, пояснения или другие поля вокруг вызова. Не выдумывай результаты.",
  "Если инструмент не нужен, ответь обычным текстом.",
  "Пользователь: "+String(question||""),
  "Danya GPT:"
 ].join("\n");
}
root.DanyaToolRuntime={calculate,parseToolCall,execute,buildPrompt};
if(typeof module!=="undefined"&&module.exports)module.exports=root.DanyaToolRuntime;
})(typeof globalThis!=="undefined"?globalThis:this);
