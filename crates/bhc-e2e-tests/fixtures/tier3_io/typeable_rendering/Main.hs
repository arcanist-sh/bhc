{-# LANGUAGE ScopedTypeVariables, TypeApplications, AllowAmbiguousTypes #-}
-- typeOf and typeRep render as GHC's Show TypeRep: applications, lists,
-- tuples, functions, and Proxy's kind argument.
import qualified Data.Map as M
import Data.Kind (Type)
import Data.Typeable

name :: forall (g :: Type). Typeable g => String
name = show (typeOf (Proxy @g))

main :: IO ()
main = do
  putStrLn (name @Int)
  putStrLn (name @(Maybe [Bool]))
  print (typeOf (3 :: Int, "x"))
  print (typeOf (Just 'c'))
  print (typeOf (M.fromList [(1 :: Int, 'a')]))
  print (typeOf (id :: Int -> Int))
  print (typeOf (Left 1 :: Either Int (Maybe Char)))
  print (typeRep (Proxy :: Proxy (Either Int)))
  print (typeOf "abc" == typeOf "", typeOf 'a' == typeOf True)
