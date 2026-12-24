SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2009-06-17 06:51:47'::timestamp AND p.PostTypeId=2 AND u.Views>=28;
