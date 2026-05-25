import numpy as np
from scipy.stats import pearsonr


def get_common_proteins(gene_expression, PPIN_network):
    expressed_gene_set = set()
    PPIN_gene_set = set()

    with open(gene_expression, 'r') as f:
        for line in f:
            items = line.strip().split('  ')
            expressed_gene_set.add(str(items[1]))

    with open(PPIN_network, 'r') as f:
        for line in f:
            items = line.strip().split('\t')
            PPIN_gene_set.add(str(items[0]))
            PPIN_gene_set.add(str(items[1]))

    common_protein_set = expressed_gene_set.intersection(PPIN_gene_set)

    protein2id = {}
    id2protein = {}

    for idx, protein in enumerate(common_protein_set):
        protein2id[protein] = idx
        id2protein[idx] = protein

    return common_protein_set, protein2id, id2protein, len(common_protein_set)


def load_gene_expression(time_interval, num_cycles, num_proteins, protein2id, gene_expression):
    total_timestamps = time_interval * num_cycles

    gene_expression_value = np.zeros(
        (num_proteins, total_timestamps),
        dtype=np.float32
    )

    with open(gene_expression, 'r') as f:
        for line in f:
            items = line.strip().split('  ')
            protein = items[1]

            if protein in protein2id:
                idx = protein2id[protein]

                for t in range(total_timestamps):
                    gene_expression_value[idx, t] = float(items[t + 2])

    return gene_expression_value


def load_static_edges(PPIN_network, protein2id):
    static_edges = set()

    with open(PPIN_network, 'r') as f:
        for line in f:
            items = line.strip().split('\t')
            p1 = items[0]
            p2 = items[1]

            if p1 in protein2id and p2 in protein2id:
                u = protein2id[p1]
                v = protein2id[p2]

                if u == v:
                    continue

                if u > v:
                    u, v = v, u

                static_edges.add((u, v))

    return list(static_edges)


def get_active_mask(gene_expression_value, time_stamp, t_in_cycle):
    expr_t = gene_expression_value[:, time_stamp]

    # For the first two timestamps of each cycle, activity is based only on
    # the current snapshot.
    if t_in_cycle < 2:
        snapshot_mean = np.mean(expr_t)
        return expr_t > snapshot_mean

    # For later timestamps, activity is based on the causal history of each
    # protein up to the current timestamp.
    active_mask = np.zeros(expr_t.shape, dtype=bool)

    for idx in range(gene_expression_value.shape[0]):
        past_values = gene_expression_value[idx, :time_stamp + 1]

        mu = np.mean(past_values)
        sigma = np.std(past_values)

        if sigma == 0:
            continue

        factor = 1 - 1 / (1 + sigma ** 2)
        threshold = mu + sigma * factor

        if expr_t[idx] >= threshold:
            active_mask[idx] = True

    return active_mask


def write_node_features(output_path, gene_expression_value, id2protein, num_proteins):
    with open(output_path, 'w+') as f:
        for idx in range(num_proteins):
            f.write(
                str(idx) + ',' +
                str(id2protein[idx]) + ',' +
                ','.join(map(str, gene_expression_value[idx, :])) +
                '\n'
            )


def build_dynamic_ppin(
    output_path,
    static_edges,
    gene_expression_value,
    time_interval,
    num_cycles,
    pcc_threshold=0.5
):
    with open(output_path, 'w+') as output_temporal_graph:

        for cycle_idx in range(num_cycles):
            for t in range(time_interval):
                time_stamp = t + cycle_idx * time_interval

                print('Current timestamp: ' + str(time_stamp))

                active_mask = get_active_mask(
                    gene_expression_value,
                    time_stamp,
                    t
                )

                for node_u, node_v in static_edges:

                    if not active_mask[node_u]:
                        continue

                    if not active_mask[node_v]:
                        continue

                    if t < 2:
                        weight = 1.0

                    else:
                        x = gene_expression_value[node_u, time_stamp - 2:time_stamp + 1]
                        y = gene_expression_value[node_v, time_stamp - 2:time_stamp + 1]

                        if np.std(x) == 0 or np.std(y) == 0:
                            continue

                        pcc = pearsonr(x, y)[0]

                        if pcc < pcc_threshold:
                            continue

                        weight = pcc

                    output_temporal_graph.write(
                        str(node_u) + ',' +
                        str(node_v) + ',' +
                        str(time_stamp) + ',' +
                        str(weight) +
                        '\n'
                    )


if __name__ == '__main__':

    gene_expression = 'GSE3431.txt'

    PPIN_network_list = [
        'DPPIN-Gavin/Static_PPIN.txt',
        'DPPIN-Ho/Static_PPIN.txt',
        'DPPIN-Ito/Static_PPIN.txt',
        'DPPIN-Uetz/Static_PPIN.txt'
    ]

    time_interval = 12
    num_cycles = 3

    for PPIN_network in PPIN_network_list:

        network_name = PPIN_network.split('/')[0]

        common_protein_set, protein2id, id2protein, num_proteins = get_common_proteins(
            gene_expression,
            PPIN_network
        )

        print('----------------------------------------------------------------------------------------------------')
        print('Static PPI network: ' + network_name)
        print('Number of appeared proteins: ' + str(num_proteins))
        print('Not every protein has to be active, actual number of nodes may be fewer than ' + str(num_proteins))

        gene_expression_value = load_gene_expression(
            time_interval,
            num_cycles,
            num_proteins,
            protein2id,
            gene_expression
        )

        write_node_features(
            network_name + '/Node_Features.txt',
            gene_expression_value,
            id2protein,
            num_proteins
        )

        static_edges = load_static_edges(
            PPIN_network,
            protein2id
        )

        print('Number of static edges considered: ' + str(len(static_edges)))

        build_dynamic_ppin(
            output_path=network_name + '/Dynamic_PPIN.txt',
            static_edges=static_edges,
            gene_expression_value=gene_expression_value,
            time_interval=time_interval,
            num_cycles=num_cycles,
            pcc_threshold=0.5
        )