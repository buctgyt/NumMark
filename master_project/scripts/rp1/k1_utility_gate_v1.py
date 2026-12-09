"""Eligibility for downstream utility: valid saved carrier and exact no-attack recovery."""
import math


def utility_gate(record):
    rec=record.get('recovery',{});checks=record.get('input_checks',{})
    n=rec.get('information_bits');errors=rec.get('errors');ber=rec.get('ber')
    coherent=(type(n) is int and n>0 and type(errors) is int and 0<=errors<=n
              and isinstance(ber,(int,float)) and math.isfinite(ber) and ber==errors/n)
    if not coherent:return {'eligible':False,'reason':'missing_or_inconsistent_no_attack_BER'}
    if errors:return {'eligible':False,'reason':'no_attack_BER_nonzero'}
    if checks.get('status')!='valid' or checks.get('budget_pass') is False or checks.get('constraints_pass') is False:
        return {'eligible':False,'reason':'carrier_constraints_not_passed'}
    return {'eligible':True,'reason':'no_attack_BER_zero_and_carrier_valid'}


def run_if_eligible(record,evaluate):
    """Do not call a model or a conversion-control evaluator when the gate closes."""
    return evaluate() if utility_gate(record)['eligible'] else None
