-- A local value whose type holds a numeric literal's type (a Map keyed by
-- unannotated literals) is not generalized: the monomorphism restriction
-- keeps the key type, so it is defaulted once and the values print as
-- strings.
import qualified Data.Map as M

main :: IO ()
main = do
  let m = M.fromList [(1, "a"), (2, "bb")]
  print (M.toList m)
  print ((\n -> M.toList n) m)
  print (M.lookup 2 m, M.elems m)
  let pairs = [(10, "x"), (20, "y")]
  print (map snd pairs, sum (map fst pairs))
  let r = 2
  print (sqrt r)
