-- Two modules declare a `Tok`: each keeps its own instances.
module Main where
import R
import qualified X2 as Y
import X2 (Tok (Sym, Num), sh2, t2)
import qualified X1 as Q (Tok (..))

class Describe a where
  describe :: a -> String

instance Describe Q.Tok where
  describe (Q.TA n) = "X1 " ++ show n
  describe Q.TB = "X1 TB"

instance Describe X2.Tok where
  describe t = "X2 " ++ show t

data Box = Box Q.Tok Y.Tok deriving (Show, Eq)

main :: IO ()
main = do
  putStrLn (describe (Q.TA 4))
  putStrLn (describe (Sym 'k'))
  print (Box Q.TB (mk 'z'))
  print (Box (TA 1) (Num 2) == Box (TA 1) (Num 2), Box TB (Num 1) == Box TB (Num 2))
  print (map (\t -> case t of { Num n -> n; Sym _ -> 0 }) [Num 3, mk 'a'])
  print (maximum (map (\x -> x) [1 :: Int, 2]), t1)
  putStrLn (sh2 ++ sh1)
  print (t2, t2 == t2)
