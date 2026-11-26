"""Export a self-contained, correctly named agent without replacing the original.

Example: python evaluation/package_agent.py --variant robust --out results/submission/group1.py
"""
import argparse
import ast
from pathlib import Path


def package(variant, source):
    names = {'robust':'CompanyRobust','half':'CompanyHalf','standalone':'CompanyStandalone',
             'prior':'CompanyPrior','learned':'CompanyLearned','slow':'CompanySlow',
             'margin':'CompanyMargin','prices':'CompanyPriceSearch','selective':'CompanySelective',
             'learned_prices':'CompanyLearnedPrices','markup_control':'CompanyMarkupControl'}
    if variant not in names:
        raise ValueError('unknown variant')
    source = source.replace('class Company1(', 'class CompanyRobust(').replace('(Company1):', '(CompanyRobust):')
    if names[variant] not in {node.name for node in ast.parse(source).body if isinstance(node,ast.ClassDef)}:
        raise ValueError('variant is not defined in the chosen source file')
    source += '\n\nclass Company1(' + names[variant] + '):\n    pass\n'
    ast.parse(source)
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=('robust','half','standalone','prior','learned','slow','margin','prices','selective','learned_prices','markup_control'),default='robust')
    p.add_argument('--source',help='Self-contained agent source; defaults to original bidding_agent.py')
    p.add_argument('--out',required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out)
    source = Path(args.source).resolve() if args.source else root/'bidding_agent.py'
    if out.resolve() == (root/'group1.py').resolve():
        raise ValueError('preserve original group1.py; choose a staging directory')
    if out.resolve() == source.resolve():
        raise ValueError('export must not overwrite the agent source')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        f.write(package(args.variant,source.read_text()))


if __name__ == '__main__':
    main()
