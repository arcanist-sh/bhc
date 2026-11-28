{-# LANGUAGE GADTs #-}
-- Type.Reflection's representations built with Type.Reflection.Unsafe,
-- GHC.Fingerprint, and GHC.Exts' RuntimeRep (BHC.RuntimeRep companion).
import GHC.Exts (Levity (..), RuntimeRep (..), VecCount, VecElem)
import GHC.Fingerprint
import Type.Reflection
import Type.Reflection.Unsafe (KindRep (..), TypeLitSort (..), mkTrApp, mkTrCon, mkTyCon, tyConKindArgs)

con :: String -> TyCon
con n = mkTyCon "base" "M" n 0 (KindRepTYPE (BoxedRep Lifted))

describe :: TypeRep a -> String
describe (Con' c ks) = "con " ++ tyConName c ++ " " ++ show (length ks)
describe (App f x) = "app (" ++ describe f ++ ") (" ++ describe x ++ ")"
describe _ = "fun"

main :: IO ()
main = do
  let int = mkTrCon (con "Int") [] :: TypeRep Int
      mi = mkTrApp (mkTrCon (con "Maybe") []) int :: TypeRep (Maybe Int)
  putStrLn (describe mi)
  print mi
  print (SomeTypeRep int == SomeTypeRep mi, SomeTypeRep int == SomeTypeRep int)
  case typeRepKind mi of
    Fun _ _ -> putStrLn "arrow"
    k -> putStrLn ("kind " ++ show k)
  case int `eqTypeRep` int of
    Just HRefl -> putStrLn "same"
    Nothing -> putStrLn "differ"
  print (fst (splitApps mi))
  print (Fingerprint 255 3, fingerprint0 == Fingerprint 0 0)
  print (BoxedRep Unlifted, [minBound .. maxBound :: VecCount], fromEnum (maxBound :: VecElem))
  print (tyConPackage (typeRepTyCon mi), tyConKindArgs (con "X"), TypeLitNat)
