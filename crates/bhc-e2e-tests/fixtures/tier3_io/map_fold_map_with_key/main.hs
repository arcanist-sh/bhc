-- Data.Map.foldMapWithKey, and printing a list built by a lambda applied in
-- place (its result type is a variable until defaulting).
import qualified Data.Map as M

main :: IO ()
main = do
  let m = M.fromList [(1, "a"), (2, "bb"), (3, "ccc")]
  print (M.foldMapWithKey (\k v -> [(k, length v)]) m)
  putStrLn (M.foldMapWithKey (\k v -> show k ++ v) m)
  print (M.foldMapWithKey (\k _ -> [k]) m)
  print ((\f n -> foldMap (\(k, v) -> f k v) (M.toList n)) (\k _ -> [k]) m)
  print (sum (M.foldMapWithKey (\k _ -> [k]) m))
