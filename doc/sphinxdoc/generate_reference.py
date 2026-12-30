#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (C) 2006-2021  Music Technology Group - Universitat Pompeu Fabra
#
# This file is part of Essentia
#
# Essentia is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the Free
# Software Foundation (FSF), either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.
#
# You should have received a copy of the Affero GNU General Public License
# version 3 along with this program. If not, see http://www.gnu.org/licenses/



import essentia.standard
import essentia.streaming
import os, re, subprocess
import sys
from pathlib import Path
import nbformat
import git


std_algo_list = [ algo for algo in dir(essentia.standard) if algo[0].isupper() ]
streaming_algo_list = [ algo for algo in dir(essentia.streaming) if algo[0].isupper() and algo not in [ 'CompositeBase'] ]
python_tutorials_list = [tut for tut in Path('../../src/examples/python').glob('*.ipynb')]
pattern_name = re.compile(r'const char(\s\*|\*\s)\w+::name = "(\w+)";')
algo_path_dict = {pattern_name.search(algo_path.read_text()).group(2) : algo_path.relative_to('../../') for algo_path in Path('../../src/algorithms').rglob('*/*.cpp')}

# Streaming helpers under src/essentia/streaming/algorithms (not in src/algorithms).
AUXILIARY_STREAMING_SOURCE = {
    'RingBufferInput': (
        Path('../../src/essentia/streaming/algorithms/ringbufferinput.cpp'),
        Path('../../src/essentia/streaming/algorithms/ringbufferinput.h'),
    ),
    'RingBufferOutput': (
        Path('../../src/essentia/streaming/algorithms/ringbufferoutput.cpp'),
        Path('../../src/essentia/streaming/algorithms/ringbufferoutput.h'),
    ),
    'RingBufferVectorOutput': (
        Path('../../src/essentia/streaming/algorithms/ringbuffervectoroutput.cpp'),
        Path('../../src/essentia/streaming/algorithms/ringbuffervectoroutput.h'),
    ),
    'VectorOutput': (
        Path('../../src/essentia/streaming/algorithms/vectoroutput.h'),
        Path('../../src/essentia/streaming/algorithms/vectoroutput.h'),
    ),
}


def auxiliary_streaming_algorithms():
    """Manual reference entries for C++ streaming I/O helpers (not in Python bindings)."""
    return [
        {
            'name': 'RingBufferInput',
            'mode': 'streaming mode (C++ only)',
            'category': 'Input/Output',
            'inputs': [],
            'outputs': [
                {'name': 'signal', 'type': 'Real',
                 'description': 'audio stream read from the ring buffer'},
            ],
            'parameters': [
                {'name': 'bufferSize', 'type': 'integer', 'range': None, 'default': '8192',
                 'description': 'the size of the ringbuffer'},
            ],
            'description': (
                'This algorithm gets data from an input ringbuffer of type Real that is fed '
                'into the essentia streaming mode.\n\n'
                'Samples are pushed from another thread with ``add(Real* inputData, int size)``. '
                'If the buffer does not have enough free space, ``add`` throws an exception.\n\n'
                'Create with ``streaming::AlgorithmFactory::create("RingBufferInput")``, '
                'connect output ``signal`` into the network, and drive the scheduler (for example '
                'with ``runGenerator``). See also ``src/examples/streaming_ringbuffertofile.cpp`` '
                'and :doc:`../auxiliary_io_algorithms`.'
            ),
            'source_cpp': AUXILIARY_STREAMING_SOURCE['RingBufferInput'][0],
            'source_h': AUXILIARY_STREAMING_SOURCE['RingBufferInput'][1],
        },
        {
            'name': 'RingBufferOutput',
            'mode': 'streaming mode (C++ only)',
            'category': 'Input/Output',
            'inputs': [
                {'name': 'signal', 'type': 'Real',
                 'description': 'the input signal that should go into the ringbuffer'},
            ],
            'outputs': [],
            'parameters': [
                {'name': 'bufferSize', 'type': 'integer', 'range': None, 'default': '8192',
                 'description': 'the size of the ringbuffer'},
            ],
            'description': (
                'This algorithm fills an output ringbuffer of type Real that can be read from '
                'a different thread.\n\n'
                'Another thread retrieves samples with ``get(Real* outputData, int max)``, which '
                'returns how many values were copied.\n\n'
                'Create with ``streaming::AlgorithmFactory::create("RingBufferOutput")``. '
                'See :doc:`../auxiliary_io_algorithms`.'
            ),
            'source_cpp': AUXILIARY_STREAMING_SOURCE['RingBufferOutput'][0],
            'source_h': AUXILIARY_STREAMING_SOURCE['RingBufferOutput'][1],
        },
        {
            'name': 'RingBufferVectorOutput',
            'mode': 'streaming mode (C++ only)',
            'category': 'Input/Output',
            'inputs': [
                {'name': 'signal', 'type': 'vector<Real>',
                 'description': 'one frame per token, stored into the ring buffer'},
            ],
            'outputs': [],
            'parameters': [
                {'name': 'bufferSize', 'type': 'integer', 'range': None, 'default': '8192',
                 'description': 'size of the ringbuffer (in Real elements)'},
            ],
            'description': (
                'This algorithm fills an output ringbuffer of type Real that can be read from '
                'a different thread.\n\n'
                'The format in the ringbuffer is one value that is the number of values that make '
                'up one frame, followed by the actual frame data.\n\n'
                'Create with ``streaming::AlgorithmFactory::create("RingBufferVectorOutput")``. '
                'See :doc:`../auxiliary_io_algorithms`.'
            ),
            'source_cpp': AUXILIARY_STREAMING_SOURCE['RingBufferVectorOutput'][0],
            'source_h': AUXILIARY_STREAMING_SOURCE['RingBufferVectorOutput'][1],
        },
        {
            'name': 'VectorOutput',
            'mode': 'streaming mode (C++ only)',
            'category': 'Input/Output',
            'inputs': [
                {'name': 'data', 'type': 'TokenType',
                 'description': 'the input data'},
            ],
            'outputs': [],
            'parameters': [],
            'description': (
                'Template class that pushes all data coming at its input into a ``std::vector``. '
                'You do not need to configure an acquire size: the algorithm chooses how many '
                'tokens to acquire based on sink availability.\n\n'
                'Instantiate ``VectorOutput<TokenType>`` and connect its input ``data``, or use '
                '``connect(source, std::vector<T>&)`` / ``source >> vector`` helpers in '
                '``vectoroutput.h``. See :doc:`../streaming_architecture` and '
                ':doc:`../auxiliary_io_algorithms`.'
            ),
            'source_cpp': AUXILIARY_STREAMING_SOURCE['VectorOutput'][0],
            'source_h': AUXILIARY_STREAMING_SOURCE['VectorOutput'][1],
        },
    ]

def replace_math_symbols(s):
    while True:
        s, replaced = re.subn(r'(\W)pi(\W)', r'\1π\2', s, 1)
        if not replaced: break

    while True:
        s, replaced = re.subn(r'(\W)inf(\W)', r'\1∞\2', s, 1)
        if not replaced: break

    return s

def TR(s):
    '''Escape necessary characters for ReST formatting'''
    if s == '': return '""'

    s = s.replace('*', '\\*')

    s = replace_math_symbols(s)

    return s

def TR_DESC(s):
    '''Escape necessary characters / adjust layout for ReST formatting for the description field'''
    # find all bullet lists which are not preceded by an empty line and adds one (also
    # add 1 at the end just to make sure)
    s = re.sub(r'([^\n])((?:\n[ \t]+-.*)+)', r'\1\n\2\n', s)

    # replace '|' when it is used for absolute value
    s = s.replace('|', '\\|')

    # replace math constants
    s = replace_math_symbols(s)

    # make sure there is always an empty line before the references
    s = s.replace('References:\n', '\nReferences:\n')

    # add an empty line in all cases at the end, makes ReST happier when we're in the
    # middle of a bullet list (such as the refs section)
    s = s + '\n\n'

    return s

def algo_link(algoname, mode):
    mode_abbr = 'std' if mode == 'standard' else 'streaming'
    return "%s `(%s) <%s_%s.html>`__" % (algoname, mode, mode_abbr, algoname)

def related_algos(algo_doc):

    lines = []
    if algo_doc['mode'] == 'standard mode' and algo_doc['name'] in streaming_algo_list:
        lines.append(algo_link(algo_doc['name'], 'streaming'))
    elif algo_doc['mode'] == 'streaming mode' and algo_doc['name'] in std_algo_list:
        lines.append(algo_link(algo_doc['name'], 'standard'))

    lines += [algo_link(a, 'standard') for a in std_algo_list
                                            if a != algo_doc['name'] and
                                            algo_doc['description'].count(a)]

    lines += [algo_link(a, 'streaming') for a in streaming_algo_list
                                            if a != algo_doc['name'] and
                                            algo_doc['description'].count(a)]

    if lines:
        return ['See also',
                '--------',
                '',
                '\n'.join(sorted(lines))]
    return []

def tutorial_link(tutorial_name):
    """
    Create link given tutorial file name
    """
    return f"{tutorial_name} `(Link) <../{tutorial_name}.html>`__"

    ## NOTE: Possible Improvements
    ## 1. Check if a more robust way exists to get the file link
    ## 2. Display the title of tutorial instead of file name

def is_word_in_jupyternb(word, path):
    """
    Finds if a word is used in the code cells of given notebook
    Return True if word found, False if not
    """
    with open(path) as f:
        nbcontent = nbformat.read(f, as_version=nbformat.NO_CONVERT)

    for cell in nbcontent['cells']:
        if cell['cell_type'] == "code":
            if(cell['source'].find(word) != -1):
                return True
    return False

def related_tutorials(algo_doc):
    """
    Get all python tutorials related to the algorithm
    """
    lines = []

    lines += [tutorial_link(tut_file.stem) for tut_file in python_tutorials_list
                                        if is_word_in_jupyternb(algo_doc['name'], tut_file)]

    if lines:
        return ['Related tutorials',
                '-----------------',
                '',
                ' | '.join(sorted(lines)),
                '']
    return []

    ## NOTE: Possible Optimizations
    ## 1. This function currently runs once for each algorithm. Each algorithm will go through all the files.
    ## 2. First Optimization - Create an index from each algorithm to file.
    ## 3. Use this mapping to go from algorithm to list of tutorial files in O(1) time.

def source_links(algo_doc):
    """
    Get the source cpp and header links for the algorithm
    """
    # Get build commit
    repo = git.Repo(search_parent_directories=True)
    commit_id = repo.git.describe('--long')

    # Source Directory and URL Prefix
    URL_PREFIX = f'https://github.com/MTG/essentia/blob/{commit_id}/'

    if algo_doc.get('source_cpp') and algo_doc.get('source_h'):
        cpp_path = algo_doc['source_cpp']
        header_path = algo_doc['source_h']
    else:
        cpp_path = algo_path_dict.get(algo_doc['name'], None)
        if not cpp_path:
            return None
        header_path = cpp_path.with_suffix('.h')

    return [URL_PREFIX + str(cpp_path), URL_PREFIX + str(header_path)]

    ## NOTE: Future Modifications
    ## 1. Check if source code path can be added in algo doc itself - DONE
    ## 2. Make the URL Prefix dynamic to link to the current release version - DONE
    ## 3. Would be required when we support multiple versions of the documentation
    ## 4. Can move the URL_PREFIX to a global variable, but it looks cleaner here

def doc2rst(algo_doc, sphinxsearch=False):
    """
    Convert the algorithm documentation to RST format

    algo_doc: dict
        Dictionary containing the algorithm documentation
    sphinxsearch: bool
        Flag to indicate if the RST is for sphinx search index or for HTML rendering

    Returns
    -------
    str: RST formatted string
    """
    if sphinxsearch:
        # dummy rst files used to append algorithms to the sphinx HTML search
############################################################
# Deprecated header format.
############################################################
        # lines = [':orphan:',
        #          ''
        #          ]
        # header = 'Algorithm reference - ' + algo_doc['name'] + ' (' + algo_doc['mode'] + ')'
        # lines += [header, '=' * len(header), '']
############################################################
############################################################
        lines = [ algo_doc['name'], '=' * len(algo_doc['name']), '']
        lines += [algo_doc['mode'] + ' | ' + algo_doc['category'] + ' category', '']
    else:
        # actual rst files used to render HTMLs
        lines = [ algo_doc['name'], '=' * len(algo_doc['name']), '']
        lines += [algo_doc['mode'] + ' | ' + algo_doc['category'] + ' category', '']

    if algo_doc['inputs']:
        lines += [ 'Inputs',
                   '------',
                   ''
                   ]

        for inp in algo_doc['inputs']:
            lines.append(' - ``%s`` (*%s*) - %s' % (inp['name'], inp['type'], TR(inp['description'])))

        lines.append('')

    if algo_doc['outputs']:
        lines += [ 'Outputs',
                   '-------',
                   ''
                   ]

        for out in algo_doc['outputs']:
            lines.append(' - ``%s`` (*%s*) - %s' % (out['name'], out['type'], TR(out['description'])))

        lines.append('')

    if algo_doc['parameters']:
        lines += [ 'Parameters',
                   '----------',
                   ''
                   ]

        for param in algo_doc['parameters']:
            range_str = param['type']
            if param['range'] is not None:
                range_str += ' ∈ ' + TR(param['range'].replace(",", ", "))
            if param['default'] is not None:
                range_str += ', default = ' + TR(param['default'])

            lines.append(' - ``%s`` (*%s*) :' % (param['name'], range_str))
            lines.append('     ' + TR(param['description']))

        lines.append('')

    lines += [ 'Description',
               '-----------',
               '',
               TR_DESC(algo_doc['description'])
               ]

    links = source_links(algo_doc)
    if links:
        lines += ['Source code',
                    '-----------',
                    '',
                    ' - `C++ source code <%s>`__' % links[0],
                    ' - `C++ header file <%s>`__' % links[1],
                    '']

    lines += related_tutorials(algo_doc)
    lines += related_algos(algo_doc)

    return '\n'.join(lines)


def write_doc(filename, algo_doc):
    open(filename, 'w').write(doc2rst(algo_doc, sphinxsearch=True))


def rst2html(rst, layout_type):
    try:
        html, _ = subprocess.Popen([ 'rst2html.py', '-v', '--initial-header-level=2', '--input-encoding=UTF-8:strict' ],
                                   stdin=subprocess.PIPE,
                                   stdout = subprocess.PIPE,
                                   encoding='utf8').communicate(rst)
    except OSError:
        try:
            html, _ = subprocess.Popen([ 'rst2html', '-v', '--initial-header-level=2', '--input-encoding=UTF-8:strict' ],
                                       stdin=subprocess.PIPE,
                                       stdout = subprocess.PIPE,
                                       encoding='utf8').communicate(rst)

        except OSError:
            print('*'*100)
            print('ERROR: You need to install rst2html! (in the python docutils package)')
            print('*'*100)
            raise

    html = re.search('<body>(.*)</body>', html, re.DOTALL).groups()[0]

    algo_name = re.search('<h1.*?>(.*)</h1>', html).groups()[0]

    html = '''
{% extends "algo_description_layout_''' + layout_type + '''.html" %}
{% set title = "Algorithm reference: ''' + algo_name + '''" %}

{% block algo_description %}

''' + html + '''

{% endblock %}
'''

    return html


def write_html_doc(filename, algo_doc, layout_type):
    open(filename, 'w').write(rst2html(doc2rst(algo_doc), layout_type))


def write_algorithms_reference():
    '''
    Write all files necessary to have a complete algorithms reference in the sphinx doc.
    That includes:
     - write the _templates/algorithms_reference.html template
     - write each separate algo doc as an html template in the _templates/reference folder
     - write a essentia_reference.py file that contains a list of those (to be included in conf.py)
     - write the templates for both std & streaming algos to have the full list of algos as a sidebar
    '''

    # folder for storing HTMLs
    try: os.mkdir('_templates/reference')
    except: pass

    # folder for storing RSTs for sphinx search index
    try: os.mkdir('reference')
    except: pass


    # write the algorithms reference organized by categories
    # generate html documentation for each algorithm and create an overall list of algorithms
    algos = {}
    for algoname in std_algo_list:
        algos.setdefault(algoname, {})
        algos[algoname]['standard'] = getattr(essentia.standard, algoname).__struct__
        # __struct__ does not contain mode (perhaps it should),
        # therefore, doing a workaround so that doc2rst can know the mode
        algos[algoname]['standard']['mode'] = 'standard mode'

        # Ugly patch for MusicExtractor and FreesoundExtractor to add links to
        # their detailed documentation.
        if algoname == 'MusicExtractor':
            algos[algoname]['standard']['description'] = \
                algos[algoname]['standard']['description'].replace("essentia_streaming_extractor_music",
                    "`essentia_streaming_extractor_music <../streaming_extractor_music.html>`__")

        elif algoname == 'FreesoundExtractor':
            algos[algoname]['standard']['description'] = \
                algos[algoname]['standard']['description'].replace("essentia_streaming_extractor_freesound",
                    "`essentia_streaming_extractor_freesound <../freesound_extractor.html>`__")

        print('generating doc for standard algorithm: %s ...' % algoname)
        write_doc('reference/std_' + algoname + '.rst', algos[algoname]['standard'])
        # write_html_doc('_templates/reference/std_' + algoname + '.html',
        #                algos[algoname]['standard'],
        #                layout_type = 'std')

    for algoname in streaming_algo_list:
        algos.setdefault(algoname, {})
        algos[algoname]['streaming'] = getattr(essentia.streaming, algoname).__struct__
        algos[algoname]['streaming']['mode'] = 'streaming mode'

        print('generating doc for streaming algorithm: %s ...' % algoname)
        write_doc('reference/streaming_' + algoname + '.rst', algos[algoname]['streaming'])
        # write_html_doc('_templates/reference/streaming_' + algoname + '.html',
        #                algos[algoname]['streaming'],
        #                layout_type = 'streaming')

    auxiliary_category = 'Auxiliary input/output'
    auxiliary_index_entries = []
    auxiliary_names = []
    for algo_doc in auxiliary_streaming_algorithms():
        algoname = algo_doc['name']
        auxiliary_names.append(algoname)
        print('generating doc for auxiliary streaming algorithm: %s ...' % algoname)
        write_doc('reference/streaming_' + algoname + '.rst', algo_doc)
        short_desc = algo_doc['description'].split('\n\n')[0].replace('This algorithm ', '')
        if len(short_desc):
            short_desc = short_desc[0].capitalize() + short_desc[1:]
        link = ':doc:`C++ <reference/streaming_' + algoname + '>`'
        auxiliary_index_entries.append(
            algoname + '\n' + '^' * len(algoname) + '\n\n' +
            '(' + link + ')' + '\n\n' + short_desc.split('.')[0] + '.\n\n'
        )

    if 'VectorInput' in streaming_algo_list:
        vi_desc = (
            'Feeds tokens from a ``std::vector`` into a network. The templated C++ class '
            'supports arbitrary token types; Python exposes ``essentia.streaming.VectorInput``.'
        )
        auxiliary_index_entries.insert(0,
            'VectorInput\n^^^^^^^^^^^\n\n' +
            '(:doc:`streaming (Python) <reference/streaming_VectorInput>`)\n\n' +
            vi_desc + '\n\nSee :doc:`../auxiliary_io_algorithms`.\n\n'
        )

############################################################
############################################################

    # write the template for the std algorithms
    html = '''
{% extends "layout.html" %}
{% block body %}

<div class="algo-description-container">
{% block algo_description %}
{% endblock %}
</div>
<div class="algo-list">
    <h4><strong>Standard algorithms</strong></h4>
'''

    links = ['<a href="std_%s.html">%s</a>' % (algoname, algoname) for algoname in std_algo_list]
    html += ' | '.join(links)

    html += '''
</div>

{% endblock %}
'''
    open('_templates/algo_description_layout_std.html', 'w').write(html)


    # write the template for the streaming algorithms
    html = '''
{% extends "layout.html" %}
{% block body %}

<div class="algo-description-container">
{% block algo_description %}
{% endblock %}
</div>

<div class="algo-list">
    <h4><strong>Streaming algorithms</strong></h4>

'''

    links = ['<a href="streaming_%s.html">%s</a>' % (algoname, algoname) for algoname in streaming_algo_list]
    html += ' | '.join(links)

    html += '''
</div>

{% endblock %}
'''
    open('_templates/algo_description_layout_streaming.html', 'w').write(html)

############################################################
############################################################

    # write the essentia_reference.py file (to be included in conf.py)
    with open('essentia_reference.py', 'w') as algo_ref:
        algo_ref.write('''
standard_algorithms = {
''')
        for algo in std_algo_list:
            algo_ref.write("  'reference/std_%s': 'reference/std_%s.html',\n" % (algo, algo))

        algo_ref.write('''  }

streaming_algorithms = {
''')

        for algo in streaming_algo_list:
            algo_ref.write("  'reference/streaming_%s': 'reference/streaming_%s.html',\n" % (algo, algo))

        for algoname in auxiliary_names:
            algo_ref.write("  'reference/streaming_%s': 'reference/streaming_%s.html',\n" % (algoname, algoname))

        algo_ref.write('''  }

essentia_algorithms = {}
essentia_algorithms.update(standard_algorithms)
essentia_algorithms.update(streaming_algorithms)

''')

############################################################
############################################################

    # write the algorithms_reference.rst file (main ref file)
    algo_categories_rst = {}
    for algoname in algos:
        std_algo = None
        streaming_algo = None
        if 'standard' in algos[algoname]:
            std_algo = algos[algoname]['standard']
        if 'streaming' in algos[algoname]:
            streaming_algo = algos[algoname]['streaming']

        if std_algo and streaming_algo:
            # both standard and streaming mode exist
            if (std_algo['category'] == streaming_algo['category']):
                category = std_algo['category']
            else:
                print("WARNING: %s categories differ for standard (%s) and streaming (%s) modes" % (algoname, std_algo['category'], streaming_algo['category']))
                sys.exit()

            if (std_algo['description'] == streaming_algo['description']):
                description = std_algo['description'].split('.')[0]
            else:
                print("WARNING: %s description differ for standard (%s) and streaming (%s) modes" % (algoname, std_algo['description'], streaming_algo['description']))
                sys.exit()

        if std_algo:
            category = std_algo['category']
            description = std_algo['description'].split('.')[0]
        else:
            category = streaming_algo['category']
            description = streaming_algo['description'].split('.')[0]

        # Description for many algorithms starts with "This algorithm..." and we do not want to show that
        description = description.replace('This algorithm ', '')
        if len(description):
            description = description[0].capitalize() + description[1:]

############################################################
# Deprecated code for generating html file.
############################################################

#         links = []
#         if std_algo:
#             links.append('<a class="reference internal" href="reference/std_' + algoname + '.html"><em>standard</em></a>')
#         if streaming_algo:
#             links.append('<a class="reference internal" href="reference/streaming_' + algoname + '.html"><em>streaming</em></a>')
#         algo_html = '<div class="algo-info">' + '<header><h3>' + algoname + '</h3></header>' + '<span>(' + ', '.join(links) + ')</span>' + '<div>' + description + '</div></div>'
#         algo_categories_html.setdefault(category, [])
#         algo_categories_html[category].append(algo_html)


#     html = '''
# {% extends "layout.html" %}
# {% set title = "Algorithms reference" %}
# {% block body %}

# <div class="section" id="algorithms-reference">
# <h1>Algorithms reference<a class="headerlink" href="#algorithms-reference" title="Permalink to this headline">¶</a></h1>
# <p>Here is the complete list of algorithms which you can access from the Python interface.</p>
# <p>The C++ interface allows access to the same algorithms, and also some more which are templated
# and hence are not available in python.</p>

# <div class="section" id="algorithms">
# '''
#     for category in algo_categories_html:
#         category_id = re.sub('[^0-9a-zA-Z]+', '', category.lower())
#         html += '<section><h2 id=' + category_id + '>' + category + '</h2>'
#         html += '\n'.join(sorted(algo_categories_html[category]))
#         html += '</section>'
#     html += '''
# </div>

# </div>

# {% endblock %}
# '''

#     open('_templates/algorithms_reference.html', 'w').write(html)

############################################################
############################################################

        links = []
        if std_algo:
            links.append(':doc:`standard <reference/std_' + algoname + '>`')
        if streaming_algo:
            links.append(':doc:`streaming <reference/streaming_' + algoname + '>`')
        algo_rst = algoname + '\n' + '^' * len(algoname) + '\n\n' + '(' + ', '.join(links) + ')' + '\n\n' + description + '\n\n'
        algo_categories_rst.setdefault(category, [])
        algo_categories_rst[category].append(algo_rst)

    rst =  "Algorithms reference" + \
        "\n=====================\n\n" + \
        "Here is the complete list of algorithms which you can access from the Python interface.\n\n" + \
        "The C++ interface allows access to the same algorithms, and also some more which are " + \
        "templated and hence are not available in python. See :doc:`auxiliary_io_algorithms` for " + \
        "auxiliary streaming input/output helpers (``VectorInput`` / ``VectorOutput``, " + \
        "``RingBufferInput``, ``RingBufferOutput``, ``RingBufferVectorOutput``).\n\n"
    for category in algo_categories_rst:
        rst += category + '\n' + '-' * len(category) + '\n\n'
        rst += '\n'.join(sorted(algo_categories_rst[category]))
    if auxiliary_index_entries:
        rst += auxiliary_category + '\n' + '-' * len(auxiliary_category) + '\n\n'
        rst += '\n'.join(auxiliary_index_entries)
    rst += '\n'

    open('algorithms_reference.rst', 'w').write(rst)


if __name__ == '__main__':
    print("Loading Essentia with python=%s" % sys.executable)
    write_algorithms_reference()
