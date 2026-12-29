"""Qwen4 text and function-call wire format. Tools run only in the client."""
import json
import math
import re
import secrets

MODEL = 'qwen4-swift'
WINDOW = 262144
NAME = r'[a-zA-Z0-9_.:-]+'
TOOLS = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={{function-name}}>
<parameter={{parameter-name}}>
{{parameter-value}}
</parameter>
</function>
</tool_call>"""


class Invalid(ValueError):
    """A request Tern does not accept. Messages are fixed text, never request content."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def plain(value):
    if isinstance(value, list):
        require(all(p.get('type') == 'text' for p in value), 'text only')
        value = ''.join(p['text'] for p in value)
    require(isinstance(value, str), 'expected text')
    return value


class Parts(list):
    """Prompt text as (text, literal) pieces. Literal pieces came from the client."""

    def add(self, text, literal=False):
        if text:
            self.append((text, literal))
        return self

    def text(self):
        return ''.join(t for t, _ in self)


def previous_parts(call, out):
    f = call['function']
    args = json.loads(f['arguments'])
    out.add('<tool_call>\n<function=').add(f['name'], True).add('>\n')
    for key, val in args.items():
        text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        out.add('<parameter=').add(key, True).add('>\n').add(text, True).add('\n</parameter>\n')
    return out.add('</function>\n</tool_call>')


def previous(call):
    return previous_parts(call, Parts()).text()


def ordered_fields(obj, fields):
    """Go struct order, then sorted extension keys. Preserve property-name order."""
    return {k:obj[k] for k in (*fields,*sorted(obj.keys()-set(fields))) if k in obj}


def tool_schema(schema, *, root=False):
    # Ollama 0.40.21 api.ToolFunctionParameters and api.ToolProperty differ.
    fields = (('type','$defs','items','required','properties') if root else
              ('anyOf','type','items','description','enum','properties','required'))
    out = ordered_fields(schema,fields)
    if not out.get('required'):
        out.pop('required',None)
    if root:
        out.setdefault('type','')
        out.setdefault('properties',None)
    if isinstance(out.get('properties'),dict):
        out['properties'] = {name:tool_schema(prop) if isinstance(prop,dict) else prop
                             for name,prop in out['properties'].items()}
    if not root and isinstance(out.get('anyOf'),list):
        out['anyOf'] = [tool_schema(item) if isinstance(item,dict) else item for item in out['anyOf']]
    return ordered_fields(out,fields)


def tool_definition(tool):
    definition = ordered_fields(tool,('type','items','function'))
    function = ordered_fields(tool['function'],('name','description','parameters'))
    if not function.get('description'):
        function.pop('description',None)
    function['parameters'] = tool_schema(function.get('parameters') or {},root=True)
    definition['function'] = function
    return definition


def render(messages, effort='high', tools=(), *, legacy_tools=False):
    prompt,schemas,_ = _render(messages,effort,tools,legacy_tools=legacy_tools)
    return prompt,schemas


def _render(messages, effort, tools, *, legacy_tools=False):
    parts, schemas, system_end = _render_parts(messages, effort, tools, legacy_tools=legacy_tools)
    return parts.text(), schemas, system_end


_TOOLS_HEAD, _TOOLS_TAIL = (x.replace('{{', '{').replace('}}', '}') for x in TOOLS.split('{}'))


def _render_parts(messages, effort, tools, *, legacy_tools=False):
    require(isinstance(messages, list) and messages, 'messages required')
    require(effort in ('high','low','off','xhigh'), 'invalid effort')
    system = f'Reasoning effort is set to {effort}.'
    schemas = {}
    for t in tools:
        f = t['function']
        name = f['name']
        require(t['type']=='function' and re.fullmatch(NAME, name) and name not in schemas,
                'invalid function definition')
        schemas[name] = f.get('parameters', {})
    turns = Parts().add('<|im_start|>system\n'+system)
    if tools:
        definitions = tools if legacy_tools else map(tool_definition,tools)
        turns.add('\n\n' + _TOOLS_HEAD)
        turns.add('\n'.join(json.dumps(t,ensure_ascii=False) for t in definitions), True)
        turns.add(_TOOLS_TAIL)
    turns.add('<|im_end|>\n')
    system_end = None
    pending, responses = [], {}
    for m in messages:
        role = m['role']
        if role == 'developer':
            role = 'system'
        require(role in ('system','user','assistant','tool'), 'unsupported role')
        if role!='system' and system_end is None:
            system_end = len(turns.text())
        raw = m.get('content')
        if role in ('user','system') and isinstance(raw,list):
            # The compatible chat adapter maps each text part to a turn, including
            # Qwen Code's separate reminders. Validate each one before rendering.
            require(raw, 'empty message')
            require(not pending, 'incomplete tool results')
            for part in raw:
                turns.add(f'<|im_start|>{role}\n').add(plain([part]), True).add('<|im_end|>\n')
            continue
        content = plain(raw if raw is not None else '')
        if role == 'tool':
            key = m['tool_call_id']
            require(key in pending and key not in responses, 'unexpected tool response')
            responses[key] = content
            if len(responses)==len(pending):
                for k in pending:
                    turns.add('<|im_start|>tool\n').add(responses[k], True).add('\n<|im_end|>\n')
                pending, responses = [], {}
            continue
        require(not pending, 'incomplete tool results')
        if role == 'assistant':
            calls = m.get('tool_calls') or []
            pending = [c['id'] for c in calls]
            require(len(set(pending))==len(pending), 'duplicate call id')
            turns.add('<|im_start|>assistant\n<think></think>').add(content.strip(), True)
            for call in calls:
                previous_parts(call, turns)
            turns.add('<|im_end|>\n')
            continue
        turns.add(f'<|im_start|>{role}\n').add(content, True).add('<|im_end|>\n')
    require(not pending and messages[-1]['role']!='assistant', 'expected user or tool input')
    if system_end is None:
        system_end = len(turns.text())
    turns.add('<|im_start|>assistant\n<think>' + ('</think>' if effort=='off' else ''))
    return turns, schemas, system_end


_LITERAL = {}


def _literal_tokenizer(tokenizer):
    """The same tokenizer without added tokens, and a matcher for those tokens."""
    key = id(tokenizer)
    if key not in _LITERAL:
        from tokenizers import Tokenizer
        spec = json.loads(tokenizer.to_str())
        added = spec['added_tokens']
        require(not any(t['lstrip'] or t['rstrip'] or t['single_word'] or t['normalized'] for t in added),
                'unsupported added token options')
        spec['added_tokens'] = []
        # Longest first, like the tokenizer's own leftmost-longest match.
        pattern = re.compile('|'.join(re.escape(t['content'])
                                      for t in sorted(added, key=lambda t: -len(t['content']))))
        _LITERAL[key] = (tokenizer, Tokenizer.from_str(json.dumps(spec)), pattern,
                         {t['content']: t['id'] for t in added})
    return _LITERAL[key][1:]


def encode(parts, tokenizer):
    """Token ids and each token's end offset in parts.text().

    Added tokens such as <|im_end|> or <tool_call> are recognised only in
    Tern's own template. Client text, including tool results that quote
    them, is encoded as ordinary text so it cannot open or close a turn.
    Without such text the ids equal tokenizer.encode(parts.text())."""
    plain, pattern, ids_of = _literal_tokenizer(tokenizer)
    ids, ends = [], []
    pending, start, pos = [], 0, 0

    def flush():
        text = ''.join(pending)
        if text:
            enc = plain.encode(text, add_special_tokens=False)
            ids.extend(enc.ids)
            ends.extend(start + e for _, e in enc.offsets)
        pending.clear()

    for text, literal in parts:
        if literal:
            pending.append(text)
        else:
            i = 0
            for m in pattern.finditer(text):
                pending.append(text[i:m.start()])
                flush()
                ids.append(ids_of[m[0]])
                ends.append(pos + m.end())
                start = pos + m.end()
                i = m.end()
            pending.append(text[i:])
        pos += len(text)
    flush()
    return ids, ends


def parse_calls(text, schemas):
    """A malformed block invalidates the entire batch. Never execute anything here."""
    calls = []
    while text.strip():
        call = re.match(r'\s*<tool_call>\s*<function=('+NAME+r')>\s*',text)
        require(call and call[1] in schemas,'unrecognized tool call')
        name = call[1]
        spec = schemas[name]
        text = text[call.end():]
        args = {}
        while text.startswith('<parameter='):
            p = re.match(r'<parameter=('+NAME+r')>\n?(.*?)\n?</parameter>\s*',text,re.S)
            require(p and p[1] not in args,'invalid or duplicate tool parameter')
            key, value = p.groups()
            props = spec.get('properties', {})
            require(key in props or spec.get('additionalProperties') is not False, 'unknown parameter')
            kind = props.get(key,{}).get('type')
            if kind in ('boolean','integer','number','array','object','null'):
                # The model often writes Python's True and False.
                value = json.loads(value.lower() if kind=='boolean' else value)
                types = dict(boolean=(bool,),integer=(int,),number=(int,float),
                             array=(list,),object=(dict,),null=(type(None),))
                require(type(value) in types[kind], 'wrong parameter type')
            args[key] = value
            text = text[p.end():]
        # The model sometimes ends its turn right after a complete function, without the last tag.
        end = re.match(r'</function>\s*(?:</tool_call>|\Z)',text)
        require(end and set(spec.get('required',[]))<=args.keys(), 'incomplete tool call')
        text = text[end.end():]
        calls.append(dict(type='function',id='call_'+secrets.token_hex(10),
                          function=dict(name=name, arguments=json.dumps(args,allow_nan=False))))
    return calls


def forced_opening(choice, tools):
    """The start of the tool call that `required`, or a choice of one function, asks for.

    Tern writes it at the end of the prompt, so the model can only complete a call. Thinking is off
    for these requests, because it would have to come first. The finished call is checked as usual."""
    if choice in ('auto','none',None):
        return None
    names = [t['function']['name'] for t in tools]
    if choice!='required':
        require(isinstance(choice,dict) and choice.get('type')=='function'
                and isinstance(choice.get('function'),dict), 'unsupported tool_choice')
        name = choice['function'].get('name')
        require(name in names, 'tool_choice names an unknown function')
        names = [name]
    require(names, 'tool_choice needs tools')
    opening = Parts().add('<tool_call>\n<function=')
    return opening.add(names[0],True).add('>\n') if len(names)==1 else opening


# Fed in the model's place when a reply reaches its thinking budget.
CLOSE_THINKING = ('\n\nI have reached the thinking limit for this reply. I will use what I know now, say what is '
                  'still uncertain, and take the next step.\n</think>\n\n')


def prepare(data, tokenizer, *, shared_prefix=False):
    require(data.get('model')==MODEL, 'unknown model')
    require(type(data.get('stream',False)) is bool and data.get('n',1)==1, 'single completion only')
    require(not any(data.get(k) for k in ('stop','logprobs','response_format','frequency_penalty',
                                           'presence_penalty','logit_bias','functions')),
            'unsupported generation option')
    require(data.get('top_p',1)==1, 'only top_p=1 supported')
    choice = data.get('tool_choice','auto')
    tools = data.get('tools') or [] if choice!='none' else []
    effort = data.get('reasoning_effort','high')
    effort = {'none':'off','medium':'high','max':'xhigh'}.get(effort,effort)
    # Qwen Code drops thinking_budget from extra_body when the effort level changes, but not the tern_ name.
    budget = data.get('tern_thinking_budget',data.get('thinking_budget'))
    require(budget is None or (type(budget) is int and 0<=budget<=WINDOW),'invalid thinking budget')
    if budget==0:
        effort = 'off'
    opening = forced_opening(choice,tools)
    if opening:
        effort = 'off'
    parts, schemas, system_end = _render_parts(data['messages'],effort,tools)
    ids, ends = encode(parts, tokenizer)
    forced = encode(opening, tokenizer)[0] if opening else []
    ids += forced
    ends += [math.inf]*len(forced)
    limit = data.get('max_completion_tokens',data.get('max_tokens',min(16384,WINDOW-len(ids))))
    require(type(limit) is int and 0<limit<=16384 and len(ids)+limit<=WINDOW,
            'prompt plus output exceeds context or output cap')
    capped = {}
    if budget and effort!='off':
        # Leave at least half of the output for the answer. Shrink the budget instead of refusing it.
        close = encode(Parts().add(CLOSE_THINKING),tokenizer)[0]
        budget = min(budget,limit//2)
        if budget+len(close)<limit:
            capped = dict(thinkingBudget=budget,thinkingClose=close)
    sampler = data.get('tern_sampler','native')
    require(sampler in ('native','ollama'),'expected native or ollama sampler')
    k = data.get('top_k',20)
    temp = data.get('temperature',0.3)
    seed = data.get('seed',secrets.randbits(32))
    require(type(k) is int and 1<=k<=256 and type(temp) in (int,float) and 0<=temp<=2
            and type(seed) is int and 0<=seed<2**63,'invalid sampler parameters')
    session = data.get('tern_cache')
    require(session is None or (isinstance(session,str) and re.fullmatch('[0-9a-f]{32}',session)),
            'expected a per-session cache identifier')
    share = data.get('tern_shared_prefix',shared_prefix)
    require(type(share) is bool,'invalid shared prefix option')
    shared_tokens = 0
    if share and session is not None:
        # Use actual offsets in the complete prompt, including multi-byte text.
        # Never split the last prefill chunk or include a user/tool response.
        for end in range(512,min(len(ids),3585),512):
            if ends[end-1]>system_end:
                break
            shared_tokens = end
    verify = data.get('tern_verify',False)
    require(type(verify) is bool, 'invalid verification flag')
    return dict(tokens=ids,limit=limit,sampler=sampler,topK=k,temperature=temp,seed=seed,thinking=effort!='off',
                cacheSession=session,sharedTokens=shared_tokens,verify=verify,**capped,
                **(dict(opening=forced) if forced else {})), schemas
