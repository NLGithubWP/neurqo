SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2011-06-04 21:11:37'::timestamp AND p.PostTypeId=2 AND u.Views>=7;
